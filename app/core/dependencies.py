from fastapi import Request


def get_container(request: Request):
    return request.app.state.container


def current_owner(request: Request) -> int:
    """本机单用户身份，不从可伪造的请求参数读取 owner_id。"""
    return request.app.state.settings.local_owner_id


def response_with_id(request: Request, data: dict):
    return {**data, "request_id": request.state.request_id}
