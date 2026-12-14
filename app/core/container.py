"""应用装配，真实服务只在 lifespan 初始化；测试可以注入隔离适配器。"""

from contextlib import suppress
from dataclasses import dataclass

from app.core.exceptions import DomainError

from app.infrastructure.chunking.splitter import TextSplitter
from app.infrastructure.database import check_database, create_database
from app.infrastructure.embeddings.factory import create_embedding_provider
from app.infrastructure.file_storage import FileStorage
from app.infrastructure.llm.qwen_chat import QwenChatProvider
from app.infrastructure.milvus.client_factory import create_milvus_client
from app.infrastructure.milvus.collection_manager import CollectionManager
from app.infrastructure.milvus.vector_retriever import VectorRetriever
from app.infrastructure.milvus.vector_writer import VectorWriter
from app.infrastructure.parsers.registry import ParserRegistry
from app.repositories.document_repository import DocumentRepository
from app.services.context_service import ContextService
from app.services.document_service import DocumentService
from app.services.generation_service import GenerationService
from app.services.qa_service import QAService
from app.services.retrieval_service import RetrievalService
from app.services.upload_service import UploadService


@dataclass
class AppContainer:
    settings: object
    engine: object
    session_factory: object
    embedding: object
    chat: object
    writer: object
    retriever: object
    milvus_client: object | None = None

    def __post_init__(self):
        self.repository = DocumentRepository(self.session_factory)
        self.storage = FileStorage(self.settings)
        self.parsers = ParserRegistry(self.settings)
        self.splitter = TextSplitter(self.settings)
        self.contexts = ContextService(self.settings, self.repository, self.embedding.profile)
        self.upload = UploadService(
            self.settings,
            self.repository,
            self.storage,
            self.parsers,
            self.splitter,
            self.embedding,
            self.writer,
        )
        self.retrieval = RetrievalService(
            self.settings, self.repository, self.embedding, self.retriever, self.contexts
        )
        self.generation = GenerationService(self.settings, self.contexts, self.chat)
        self.qa = QAService(self.settings, self.retrieval, self.generation)
        self.documents = DocumentService(self.settings, self.repository, self.storage, self.writer)

    def ready(self):
        check_database(self.engine)
        if self.milvus_client is not None:
            if not CollectionManager(self.milvus_client, self.settings).is_ready():
                raise DomainError("SERVICE_NOT_READY", "Milvus collection 尚未加载", 503, True)
        return {"status": "ready", "mysql": True, "milvus": True}

    def close(self):
        for resource in (self.embedding, self.chat, self.milvus_client):
            if resource is not None:
                with suppress(Exception):
                    resource.close()
        self.engine.dispose()


def build_container(settings):
    settings.validate_runtime()
    engine, factory = create_database(settings)
    resources = []
    try:
        check_database(engine)
        embedding = create_embedding_provider(settings)
        resources.append(embedding)
        chat = QwenChatProvider(settings)
        resources.append(chat)
        client = create_milvus_client(settings)
        resources.append(client)
        CollectionManager(client, settings).ensure_collection(embedding.profile)
        return AppContainer(
            settings,
            engine,
            factory,
            embedding,
            chat,
            VectorWriter(client, settings),
            VectorRetriever(client, settings),
            client,
        )
    except Exception:
        for resource in resources:
            with suppress(Exception):
                resource.close()
        engine.dispose()
        raise
