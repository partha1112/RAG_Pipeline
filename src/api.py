import logging

from fastapi import FastAPI
from src.utils.exceptions import PoorRetrievalQualityException
from src.service.rag_pipeline import process_input

from src.utils.schema import UserInput

api = FastAPI()
logger = logging.getLogger(__name__)

@api.post("/chat")
def chat(userInput: UserInput):
    logger.info("Chat request received for user_id=%s", userInput.user_id)

    try:
        response = process_input(userInput)
        logger.info("Chat request completed for user_id=%s", userInput.user_id)
        return {"response": response}
    except PoorRetrievalQualityException as e:
        logger.warning(
            "Poor retrieval quality for user_id=%s: error_code=%s",
            userInput.user_id,
            e.error_code,
        )
        return{
            "message": e.message,
            "error_code": e.error_code,
            "details": e.details,
        }
    except Exception:
        logger.exception("Unexpected error while processing chat for user_id=%s", userInput.user_id)
        raise


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(api, host="localhost", port=8000)