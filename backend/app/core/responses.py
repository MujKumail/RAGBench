from fastapi.responses import JSONResponse


class UTF8JSONResponse(JSONResponse):
    """JSON response that states its charset explicitly.

    JSON is UTF-8 by definition, but some clients (notably Windows PowerShell 5.1's
    Invoke-RestMethod) fall back to Latin-1 without the charset, turning "ü" into "Ã¼".
    """

    media_type = "application/json; charset=utf-8"
