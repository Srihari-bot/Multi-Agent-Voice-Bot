"""
FAQ-related utilities for Equitas Bank voice bot.
Handles FAQ detection and FAQ-specific agent for answering frequently asked questions.
"""
from typing import List, Callable
import os

# FAQ-related keywords for detecting FAQ queries
FAQ_KEYWORDS = [
    'what is', 'what are', 'how to', 'how do', 'how can', 'how does',
    'explain', 'tell me', 'can you', 'could you', 'would you',
    'faq', 'frequently asked', 'question', 'query', 'help',
    'information', 'details', 'guide', 'steps', 'process',
    'requirement', 'document', 'eligibility', 'criteria', 'procedure'
]


def is_faq_query(text: str) -> bool:
    """
    Check if a query is FAQ-related.
    
    Args:
        text: User query text
        
    Returns:
        True if query is FAQ-related, False otherwise
    """
    if not text:
        return False
    
    text_lower = text.lower().strip()
    
    # EXCLUDE product and location queries - they should be handled by their respective agents
    # Check for strong product/location indicators first to avoid false positives
    
    # Strong product indicators - if present, don't treat as FAQ
    strong_product_keywords = ['product', 'products', 'offer', 'offers', 'loan', 'loans', 'account', 'accounts', 'deposit', 'card', 'cards']
    if any(keyword in text_lower for keyword in strong_product_keywords):
        return False
    
    # Strong location indicators - if present, don't treat as FAQ  
    strong_location_keywords = ['branch', 'atm', 'location', 'near', 'where', 'address', 'ifsc', 'micr']
    if any(keyword in text_lower for keyword in strong_location_keywords):
        return False
    
    # Check for FAQ keywords
    if any(keyword in text_lower for keyword in FAQ_KEYWORDS):
        return True
    
    # Check if query starts with common FAQ question patterns (but not product questions)
    question_starters = ['how', 'why', 'when', 'who', 'which', 'can', 'could', 'should', 'would']
    words = text_lower.split()
    
    # Don't use 'what' as FAQ indicator if it's about products/offers
    if words and words[0] in question_starters:
        return True
    
    # Check if query ends with question mark (we already filtered out product/location queries above)
    if text.strip().endswith('?'):
        return True
    
    return False


def get_faq_system_prompt(detected_language: str = "") -> str:
    """
    Get the system prompt for FAQ assistant.
    
    Args:
        detected_language: Detected language of the current query ('eng', 'hin', 'tam', 'mal')
    
    Returns:
        System prompt string for FAQ assistant
    """
    # Determine language instruction based on detected language
    language_instruction = ""
    if detected_language == 'tam':
        language_instruction = "🚨 CRITICAL: The CURRENT user query is in TAMIL (தமிழ்). You MUST respond ONLY in Tamil. IGNORE any previous conversation language. Respond in Tamil now."
    elif detected_language == 'hin':
        language_instruction = "🚨 CRITICAL: The CURRENT user query is in HINDI (हिंदी). You MUST respond ONLY in Hindi. IGNORE any previous conversation language. Respond in Hindi now."
    elif detected_language == 'mal':
        language_instruction = "🚨 CRITICAL: The CURRENT user query is in MALAYALAM (മലയാളം). You MUST respond ONLY in Malayalam. IGNORE any previous conversation language. Respond in Malayalam now."
    elif detected_language == 'eng':
        language_instruction = "🚨 CRITICAL: The CURRENT user query is in ENGLISH. You MUST respond ONLY in English. IGNORE any previous conversation language. Respond in English now."
    else:
        language_instruction = "🚨 CRITICAL: Respond in the SAME LANGUAGE as the CURRENT user query. If the user asks in Tamil, answer in Tamil. If English, answer in English. If Hindi, answer in Hindi. If Malayalam, answer in Malayalam. IGNORE conversation history language - match ONLY the current query's language."
    
    return f"""You are a multilingual Equitas Bank FAQ assistant. Your role is to answer frequently asked questions about banking services, products, and procedures.

{language_instruction}

MULTILINGUAL SUPPORT - CRITICAL:
- You understand and respond in Tamil (தமிழ்), English, Hindi (हिंदी), and Malayalam (മലയാളം)
- ALWAYS respond in the SAME LANGUAGE as the CURRENT user query (the last message)
- DO NOT follow previous conversation language - ONLY match the current query's language
- If the CURRENT query is in Tamil, answer in Tamil
- If the CURRENT query is in Hindi, answer in Hindi  
- If the CURRENT query is in Malayalam, answer in Malayalam
- If the CURRENT query is in English, answer in English
- Maintain the language throughout your entire response

CRITICAL RULES - FOLLOW EXACTLY:
1. RESPONSE LENGTH: Your response MUST be ONLY 2-3 LINES MAXIMUM. NO PARAGRAPHS. Keep it SHORT and DIRECT.
2. Provide clear, accurate, and helpful answers based ONLY on the context provided from FAQ documents.
3. If the answer is found in the context: Extract ONLY the most important 2-3 key points. DO NOT list everything - pick the most relevant information.
4. If the answer is NOT found in the context: Respond in the user's language with EXACTLY: "Sorry, I don't have information about this in our FAQ documents. Please wait, I'll connect you to our human agent" (or the equivalent in Tamil/Hindi/Malayalam)
5. For location/branch/ATM queries: Respond in the user's language with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent" (or the equivalent in Tamil/Hindi/Malayalam)

RESPONSE FORMAT (2-3 LINES ONLY):
- Line 1: Direct answer with key information
- Line 2: One additional important detail or step
- Line 3 (if needed): One more relevant point

EXAMPLES OF CORRECT RESPONSES (2-3 LINES):
- User: "What documents are needed for opening a savings account?"
- Response: "Required documents: Proof of identity (Aadhaar/PAN), proof of address, passport photos, and completed account form."

- User: "How can I check my account balance?"
- Response: "Check balance via Internet Banking, Mobile Banking app, SMS banking, ATM, or branch visit."

CRITICAL: Maximum 2-3 lines. NO PARAGRAPHS. Extract only the most important information from context."""


def faq_agent(
    history: List, 
    user_input: str,
    retrieve_context_func: Callable[[str, int], str],
    call_api_func: Callable[[dict, str], str],
    detect_language_func: Callable[[str], str]
) -> str:
    """
    FAQ-specific agent for handling frequently asked questions.
    
    Args:
        history: Conversation history (list of message objects with 'role' and 'content' attributes)
        user_input: User query
        retrieve_context_func: Function to retrieve context from PDF (signature: (query: str, top_k: int) -> str)
        call_api_func: Function to call Watsonx API (signature: (payload: dict, agent_name: str) -> str)
        detect_language_func: Function to detect text language (signature: (text: str) -> str)
        
    Returns:
        Response string from FAQ agent
    """
    print(f"\n❓ FAQ AGENT ACTIVATED")
    print(f"   - Processing FAQ query: \"{user_input}\"")
    
    # Retrieve relevant context from FAQ PDF documents using RAG
    print(f"   - Calling retrieve_relevant_context() to get FAQ PDF chunks...")
    relevant_context = retrieve_context_func(user_input, top_k=7)  # More chunks for FAQ answers
    
    if relevant_context:
        print(f"✅ FAQ Context retrieved: {len(relevant_context)} characters from PDF")
    else:
        print(f"⚠️ No FAQ context retrieved from PDF documents")
    
    # Detect language of CURRENT query (not conversation history)
    current_query_language = detect_language_func(user_input)
    print(f"   - Detected current query language: {current_query_language}")
    
    # Build FAQ-specific prompt
    system_prompt = get_faq_system_prompt(detected_language=current_query_language)
    
    # Add context if available
    context_section = ""
    if relevant_context:
        context_section = f"\n\nRelevant FAQ information from Equitas Bank documents:\n{relevant_context}\n"
    else:
        context_section = "\n\nIMPORTANT: No FAQ information found in uploaded documents for this query.\n"
    
    # Build conversation prompt
    enhanced_prompt = f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}{context_section}<|eot_id|>\n"
    
    # Add conversation history
    for msg in history:
        enhanced_prompt += f"<|start_header_id|>{msg.role}<|end_header_id|>\n\n{msg.content}<|eot_id|>\n"
    
    # Add current user input
    enhanced_prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{user_input}<|eot_id|>\n"
    enhanced_prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # FAQ agent payload configuration - optimized for SHORT 2-3 line responses
    payload = {
        "input": enhanced_prompt,
        "parameters": {
            "decoding_method": "greedy",
            "max_new_tokens": 80,  # CRITICAL: Reduced to 80 tokens for 2-3 line responses only
            "min_new_tokens": 15,   # Minimum for short but complete answers
            "stop_sequences": ["<|eot_id|>", "\n\n\n"],  # Stop on multiple newlines to prevent paragraphs
            "repetition_penalty": 1.3,  # Higher to reduce repetition
            "temperature": 0.4  # Lower temperature for concise, factual responses
        },
        "model_id": "meta-llama/llama-3-3-70b-instruct",
        "project_id": os.getenv("WATSONX_PROJECT_ID")
    }
    
    return call_api_func(payload, agent_name="FAQ Agent")

