import logging
from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from src.service.ustream_services import fetch_user_data_with_retry
from src.utils.exceptions import PoorRetrievalQualityException
from src.service.input_processor import rewrite_input
from src.service.vectorstore import fetch_from_cache, get_documents_without_metadata, add_to_cache
from src.llm import llm
from src.guardrails.validator import vaidate_output, validate_input
from src.utils.schema import UserInput
from datetime import datetime

logger = logging.getLogger(__name__)

def process_input(userInput : UserInput):

<<<<<<< Updated upstream
    user_info = asyncio.run(fetch_user_data_with_retry(userInput.user_id))
=======
    
    # user_info = asyncio.run(fetch_user_data_with_retry(userInput.user_id))
>>>>>>> Stashed changes

    if user_info:
        return user_info
    
    start_time = datetime.now()
    input_query = userInput.message
    validation_result = validate_input(input_query)
    if not validation_result["is_valid"]:
        logger.info(
            "Input validation rejected request for user_id=%s with status=%s",
            userInput.user_id,
            validation_result["status"],
        )
        return f"Your question is {validation_result['status']}. Please rephrase your question and try again."
    end_time = datetime.now()
    duration = end_time - start_time
    logger.info("Input validation completed in %s ms", round(duration.total_seconds() * 1000, 2))

    start_time = datetime.now()
    rewritten_input = rewrite_input(input_query)
    end_time = datetime.now()
    duration = end_time - start_time
    logger.info("Query rewriting completed in %s ms", round(duration.total_seconds() * 1000, 2))

    start_time = datetime.now()
    cache_response = fetch_from_cache(rewritten_input)
    end_time = datetime.now()
    duration = end_time - start_time
    logger.info("Cache read completed in %s ms", round(duration.total_seconds() * 1000, 2))
    
    if cache_response:
        logger.info("Cache hit for user_id=%s", userInput.user_id)
        return cache_response
    logger.info("Cache miss for user_id=%s", userInput.user_id)

    start_time = datetime.now()
    documents = get_documents_without_metadata(rewritten_input)
    end_time = datetime.now()
    duration = end_time - start_time
    logger.info("Document retrieval completed in %s ms", round(duration.total_seconds() * 1000, 2))

    score = documents[0][1]
    logger.info("Document retrieval score=%s", score)
    if score < 0.5 :
        logger.warning(
            "Retrieval quality threshold failed for user_id=%s: score=%s",
            userInput.user_id,
            score,
        )
        raise PoorRetrievalQualityException()


    start_time = datetime.now()
    prompt_doc = documents[0][0].page_content

    PROMPT_TEMPLATE = f"""You are an accurate and helpful HR Assistant. Your role is to answer employee questions using ONLY the official HR documentation provided below.

    Strict Guidelines:
    1. Base your answer strictly on the facts present in the provided context. Do not assume, extrapolate, or bring in outside knowledge.
    2. If the provided context does not contain enough information to answer the question, clearly state: "I'm sorry, but the provided HR documentation does not contain information to answer your question."
    3. Keep your tone professional, concise, and helpful.

    Context:
    {prompt_doc}
    
    """
    messages = [SystemMessage(content=PROMPT_TEMPLATE), HumanMessage(content=input_query)]
    response = llm.invoke(messages)

    val_res = vaidate_output(response.content, prompt_doc, rewritten_input)

    logger.info("Output validation status=%s", val_res)

    end_time = datetime.now()
    duration = end_time - start_time
    logger.info("Model inference completed in %s ms", round(duration.total_seconds() * 1000, 2))

    start_time = datetime.now()
    add_to_cache(rewritten_input, response.content)
    end_time = datetime.now()
    duration = end_time - start_time
    logger.info("Cache write completed in %s ms", round(duration.total_seconds() * 1000, 2))

    logger.info("RAG pipeline completed for user_id=%s", userInput.user_id)
    return response.content

    

    
