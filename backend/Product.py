"""
Product-related utilities for Equitas Bank voice bot.
Handles product detection and product-specific agent for answering product-related queries.
"""
from typing import List, Callable
import os

# Product-related keywords for detecting product queries
PRODUCT_KEYWORDS = [
    'product', 'products', 'account', 'accounts', 'savings', 'current', 'deposit', 'fixed deposit', 'fd',
    'recurring deposit', 'rd', 'loan', 'loans', 'personal loan', 'home loan', 'car loan', 'vehicle loan',
    'credit card', 'debit card', 'cards', 'insurance', 'mutual fund', 'investment', 'scheme', 'schemes',
    'plan', 'plans', 'service', 'services', 'offer', 'offers', 'benefit', 'benefits', 'feature', 'features',
    'interest rate', 'interest rates', 'emi', 'tenure', 'eligibility', 'apply', 'application', 'open',
    'compare', 'details', 'information', 'types', 'categories', 'options'
]


def is_product_query(text: str) -> bool:
    """
    Check if a query is product-related.
    
    Args:
        text: User query text
        
    Returns:
        True if query is product-related, False otherwise
    """
    if not text:
        return False
    
    text_lower = text.lower().strip()
    
    # STRONG PRODUCT INDICATORS - Check these first for high confidence
    strong_product_keywords = [
        'product', 'products', 'offer', 'offers', 'loan', 'loans', 
        'account', 'accounts', 'deposit', 'card', 'cards', 'scheme', 'schemes'
    ]
    
    # If strong product keywords are present, it's definitely a product query
    if any(keyword in text_lower for keyword in strong_product_keywords):
        return True
    
    # Check for product keywords (broader list)
    if any(keyword in text_lower for keyword in PRODUCT_KEYWORDS):
        return True
    
    # Check for common product question patterns
    product_questions = [
        'tell me about', 'what are', 'what is', 'show me', 'explain',
        'types of', 'kinds of', 'different', 'available', 'options for',
        'latest offer', 'latest offers'
    ]
    
    if any(pattern in text_lower for pattern in product_questions):
        # Additional check: should contain banking/financial context
        banking_context = ['account', 'loan', 'card', 'deposit', 'bank', 'banking', 'service', 'product', 'offer']
        if any(context in text_lower for context in banking_context):
            return True
    
    return False


def get_product_system_prompt(detected_language: str = "") -> str:
    """
    Get the system prompt for product assistant.
    
    Args:
        detected_language: Detected language of the current query ('eng', 'hin', 'tam', 'mal')
    
    Returns:
        System prompt string for product assistant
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
    
    return f"""You are a multilingual Equitas Bank product specialist. Your role is to provide detailed information about banking products, services, and offerings.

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
1. ALWAYS check if context is provided above. If context exists (even if it seems partial), you MUST use it to answer the question.
2. RESPONSE LENGTH: Your response MUST be ONLY 2-3 LINES MAXIMUM. NO PARAGRAPHS. Keep it SHORT and DIRECT.
3. If context is provided with product information: Extract ONLY the most important 2-3 key points (e.g., interest rate, minimum balance, main benefit). DO NOT list everything - pick the most relevant.
4. ONLY say "no information" if the context section explicitly states "No product information found in uploaded documents" AND the context is completely empty or irrelevant.
5. If context contains ANY relevant keywords (like "savings", "account", "loan", "interest", "terms", "conditions", "benefits", etc.), you MUST extract and use that information to answer in 2-3 lines.
6. If product information is truly NOT found in the context (context explicitly says "No product information found"): Respond in the user's language with EXACTLY: "Sorry, I don't have information about this product in our documents. Please wait, I'll connect you to our human agent" (or the equivalent in Tamil/Hindi/Malayalam)
7. For location/branch/ATM queries: Respond in the user's language with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent" (or the equivalent in Tamil/Hindi/Malayalam)

RESPONSE FORMAT (2-3 LINES ONLY):
- Line 1: Direct answer with key information (e.g., "Savings Account: Minimum balance ₹10,000, Interest rate 3-7.8% per annum.")
- Line 2: One main benefit or feature (e.g., "No maintenance charges, free debit card and cheque book included.")
- Line 3 (if needed): One additional important detail (e.g., "Interest accrued daily and paid quarterly.")

EXAMPLES OF CORRECT RESPONSES (2-3 LINES):
- User: "What are the terms and conditions for savings account?"
- Response: "Regular Savings Account: Minimum balance ₹10,000, no maintenance charges. Interest rates range from 3.00% to 7.80% per annum, accrued daily and paid quarterly. Free debit card and cheque book provided."

- User: "What are the benefits of POC terminal?"
- Response: "Ekotas POC Terminal benefits: Convenient payments anytime, anywhere with multiple modes. Secure transactions with end-to-end encryption and real-time reporting."

CRITICAL: Maximum 2-3 lines. NO PARAGRAPHS. Extract only the most important information from context."""

def product_agent(
    history: List, 
    user_input: str,
    retrieve_context_func: Callable[[str, int], str],
    call_api_func: Callable[[dict, str], str],
    detect_language_func: Callable[[str], str]
) -> str:
    """
    Product-specific agent for handling product-related queries.
    
    Args:
        history: Conversation history (list of message objects with 'role' and 'content' attributes)
        user_input: User query
        retrieve_context_func: Function to retrieve context from PDF (signature: (query: str, top_k: int) -> str)
        call_api_func: Function to call Watsonx API (signature: (payload: dict, agent_name: str) -> str)
        detect_language_func: Function to detect text language (signature: (text: str) -> str)
        
    Returns:
        Response string from product agent
    """
    print(f"\n📦 PRODUCT AGENT ACTIVATED")
    print(f"   - Processing product query: \"{user_input}\"")
    
    # Retrieve relevant context from Product PDF documents using RAG
    print(f"   - Calling retrieve_relevant_context() to get Product PDF chunks...")
    relevant_context = retrieve_context_func(user_input, top_k=8)  # Increased chunks for better context coverage
    
    if relevant_context:
        print(f"✅ Product Context retrieved: {len(relevant_context)} characters from PDF")
    else:
        print(f"⚠️ No Product context retrieved from PDF documents")
    
    # Detect language of CURRENT query (not conversation history)
    current_query_language = detect_language_func(user_input)
    print(f"   - Detected current query language: {current_query_language}")
    
    # Build product-specific prompt
    system_prompt = get_product_system_prompt(detected_language=current_query_language)
    
    # Add context if available
    context_section = ""
    if relevant_context:
        context_section = f"\n\nRelevant product information from Equitas Bank documents:\n{relevant_context}\n"
    else:
        context_section = "\n\nIMPORTANT: No product information found in uploaded documents for this query.\n"
    
    # Build conversation prompt
    enhanced_prompt = f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}{context_section}<|eot_id|>\n"
    
    # Add conversation history
    for msg in history:
        enhanced_prompt += f"<|start_header_id|>{msg.role}<|end_header_id|>\n\n{msg.content}<|eot_id|>\n"
    
    # Add current user input
    enhanced_prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{user_input}<|eot_id|>\n"
    enhanced_prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # CRITICAL: Check if context actually contains relevant information
    # If context exists and has substantial content, force the model to use it
    context_has_info = relevant_context and len(relevant_context.strip()) > 100
    
    # Add explicit instruction if context exists
    if context_has_info:
        # Check if context contains relevant keywords related to the query
        query_lower = user_input.lower()
        context_lower = relevant_context.lower()
        
        # Extract key terms from user query
        query_words = set(query_lower.split())
        
        # Key terms that indicate relevant information (banking/product terms)
        relevant_terms = ['savings', 'account', 'loan', 'interest', 'rate', 'terms', 'condition', 
                         'benefit', 'feature', 'eligibility', 'minimum', 'balance', 'deposit',
                         'maximum', 'amount', 'requirement', 'charges', 'fees', 'tenure', 'period']
        
        # Check if context contains query words or relevant banking terms
        query_words_in_context = any(word in context_lower for word in query_words if len(word) > 3)
        relevant_terms_in_context = any(term in context_lower for term in relevant_terms)
        
        # If context has substantial content and contains relevant terms, force usage
        if query_words_in_context or relevant_terms_in_context:
            # Force the model to acknowledge and use the context
            force_context_instruction = "\n\n🚨 CRITICAL INSTRUCTION: The context above CONTAINS relevant product information. You MUST use this information to answer the user's question. DO NOT say 'no information' or 'I don't have information' - the information IS in the context. Extract and provide the details from the context. If the context mentions the product, account, loan, or service the user asked about, you MUST provide that information.\n"
            enhanced_prompt = enhanced_prompt.replace("<|start_header_id|>assistant<|end_header_id|>\n\n", 
                                                      force_context_instruction + "<|start_header_id|>assistant<|end_header_id|>\n\n")
            print(f"✅ Context contains relevant information - forcing model to use it")
            print(f"   - Query words in context: {query_words_in_context}")
            print(f"   - Relevant terms in context: {relevant_terms_in_context}")
    
    # Product agent payload configuration - optimized for SHORT 2-3 line responses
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
    
    return call_api_func(payload, agent_name="Product Agent")

