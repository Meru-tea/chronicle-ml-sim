"""引擎公共错误类型（零内部依赖）。

单独成模块的目的：`backend.province_actions` / `backend.main` 等调用方需要
`EngineError`，但不应该因此导入 7000 行的 `backend.engine`（会形成循环导入）。
`backend.engine` 继续 re-export 本类，因此 ``backend.engine.EngineError is
backend.errors.EngineError`` 恒成立。
"""

from __future__ import annotations


class EngineError(Exception):
    """可映射为 HTTP 状态码的引擎错误。"""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


__all__ = ["EngineError"]
