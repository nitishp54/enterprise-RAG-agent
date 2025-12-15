from fastapi import Request
from fastapi.responses import JSONResponse
import structlog

logger = structlog.get_logger(__name__)

class AppError(Exception):
    """Base exception class for domain-specific errors."""
    def __init__(self, message: str, code: str, status_code: int = 400):
        self.message = message
        self.code = code
        self.status_code = status_code
        super().__init__(self.message)

class ExternalServiceError(AppError):
    """Raised when an external service (like Groq API) fails."""
    def __init__(self, message: str, original_error: str = None):
        super().__init__(
            message=message,
            code="EXTERNAL_SERVICE_ERROR",
            status_code=502
        )
        self.original_error = original_error

class ConfigurationError(AppError):
    """Raised when the application is missing critical configuration."""
    def __init__(self, message: str):
        super().__init__(
            message=message,
            code="CONFIGURATION_ERROR",
            status_code=500
        )

async def app_error_handler(request: Request, exc: AppError):
    """
    Globally handles AppErrors and standardizes the JSON response.
    Crucial for predictable API behavior in enterprise applications.
    """
    logger.error("app_error", code=exc.code, message=exc.message, path=request.url.path)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}}
    )
