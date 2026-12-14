# MySQL 元数据迁移

应用不自动执行 MySQL DDL。部署前填写 `.env` 中的 MySQL 配置，再执行：

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
```

只生成 SQL、审阅而不连接数据库：

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head --sql
```

迁移配置通过 SQLAlchemy URL 对象加载，密码无需手工 URL 编码，也不写入 `alembic.ini`。模型 API Key 和 tokenizer 不参与迁移准备。

初始 revision 显式定义表、索引及唯一约束，没有通过运行时 ORM `create_all()` 代替历史迁移。未来修改 ORM 后需要新建并审阅新的 revision，不要修改已经部署的初始 revision。

SQLite 类型变体仅用于隔离测试迁移一致性，不代表生产数据库支持 SQLite。回退初始 revision 会删除所有业务表，只能针对明确允许清空的测试或开发库操作。
