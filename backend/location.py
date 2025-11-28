"""
Location-related utilities for Equitas Bank voice bot.
Handles location detection, keyword extraction, and location validation.
All location information is derived dynamically from PDF documents, not hardcoded.
"""
from typing import Tuple, List, Callable
import re
import os

# Location indicators/keywords (generic terms, not specific locations)
LOCATION_INDICATORS = [
    'near me', 'nearby', 'in', 'at', 'location', 'branch', 'atm', 'bank',
    'area', 'city', 'district', 'zone', 'region', 'locality', 'place'
]

# Location keywords for filtering chunks and queries (identifies location-related content)
LOCATION_KEYWORDS = [
    'branch', 'atm', 'address', 'location', 'city', 'district', 'contact', 
    'phone', 'timing', 'hours', 'ifsc'
]

# Location query keywords (for detecting location queries - generic terms only)
# Note: Removed 'in ' as it's too generic and causes false positives
LOCATION_QUERY_KEYWORDS = [
    'branch', 'atm', 'location', 'near', 'nearby', 'find', 'where', 'address', 
    'city', 'district', 'area', 'place', 'ifsc', 'micr'
]

 
def is_location_query(text: str) -> bool:
    """
    Check if a query is location-related.
    
    Args:
        text: User query text
        
    Returns:
        True if query is location-related, False otherwise
    """
    if not text:
        return False
    
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in LOCATION_QUERY_KEYWORDS)


def extract_location_keywords(query: str) -> str:
    """
    Extract location-related keywords from user query to enhance RAG retrieval.
    Uses dynamic extraction from query text, not hardcoded location lists.
    
    Args:
        query: User query text
        
    Returns:
        Enhanced query string with location keywords appended
    """
    query_lower = query.lower()
    location_keywords = []
    
    # Extract location indicators (generic terms)
    for indicator in LOCATION_INDICATORS:
        if indicator in query_lower:
            location_keywords.append(indicator)
    
    # Extract potential location names from query using pattern matching
    # Look for capitalized words or common location name patterns
    words = query.split()
    for i, word in enumerate(words):
        word_clean = re.sub(r'[^\w]', '', word.lower())
        # If word is capitalized and not a common stopword, it might be a location
        if (word[0].isupper() and len(word_clean) > 2 and 
            word_clean not in ['the', 'and', 'or', 'but', 'for', 'with', 'that', 'this']):
            location_keywords.append(word_clean)
    
    # Build enhanced query with location context
    enhanced_query = query
    if location_keywords:
        enhanced_query = f"{query} {' '.join(set(location_keywords))}"
        print(f"📍 Location keywords detected: {', '.join(set(location_keywords))}")
        print(f"🔍 Enhanced query: {enhanced_query}")
    
    return enhanced_query


def extract_mentioned_locations(query: str) -> list:
    """
    Extract location names mentioned in user query dynamically.
    Uses pattern matching to identify potential location names from the query text itself.
    
    Args:
        query: User query text
        
    Returns:
        List of mentioned location names (extracted from query, not hardcoded)
    """
    mentioned_locations = []
    query_lower = query.lower()
    
    # Words to exclude from location extraction (these are NOT location names)
    excluded_words = {
        'location', 'branch', 'atm', 'bank', 'find', 'show', 'tell', 'give', 
        'please', 'near', 'nearby', 'closest', 'nearest', 'address', 'details',
        'information', 'available', 'equitas', 'small', 'finance', 'the', 'a', 'an'
    }
    
    # Extract potential location names using pattern matching
    # Look for words that appear to be location names (capitalized, multi-word phrases, etc.)
    words = query.split()
    
    # Find capitalized words/phrases that might be location names
    location_phrase = []
    for word in words:
        word_clean = re.sub(r'[^\w]', '', word)
        word_clean_lower = word_clean.lower()
        
        # Skip excluded words
        if word_clean_lower in excluded_words:
            if location_phrase:
                # End of a potential location phrase
                if len(location_phrase) > 0:
                    mentioned_locations.append(' '.join(location_phrase))
                location_phrase = []
            continue
        
        # If word starts with capital and is substantial, it might be a location
        if len(word_clean) > 2 and word[0].isupper():
            location_phrase.append(word_clean_lower)
        elif location_phrase:
            # End of a potential location phrase
            if len(location_phrase) > 0:
                mentioned_locations.append(' '.join(location_phrase))
            location_phrase = []
    
    # Add final location phrase if exists
    if location_phrase:
        mentioned_locations.append(' '.join(location_phrase))
    
    # Also extract words after common location prepositions (for lowercase STT input)
    location_prepositions = ['in', 'at', 'near', 'around', 'within', 'from']
    for prep in location_prepositions:
        pattern = f' {prep} '
        if pattern in f' {query_lower} ':
            # Find word(s) after preposition
            idx = query_lower.find(pattern)
            if idx != -1:
                after_prep = query_lower[idx + len(pattern):].strip()
                # Extract next 1-3 words as potential location, excluding common words
                after_words = after_prep.split()[:3]
                potential_words = [w for w in after_words if len(w) > 2 and w not in excluded_words]
                if potential_words:
                    potential_loc = ' '.join(potential_words)
                    if potential_loc and potential_loc not in mentioned_locations:
                        mentioned_locations.append(potential_loc)
    
    # CRITICAL: For speech input (all lowercase), extract any significant words not in excluded list
    # This handles cases like "please find the vellore branch" where "vellore" isn't capitalized
    if not mentioned_locations:
        # Extract all words that could be locations (not in excluded list, length > 3)
        potential_locations = [
            word.lower() for word in words 
            if len(word) > 3 and word.lower() not in excluded_words 
            and not word.lower().startswith('branch') 
            and not word.lower().startswith('atm')
        ]
        
        # If we found potential locations, add them
        if potential_locations:
            # Take the most likely location (usually the first substantial word after prepositions)
            mentioned_locations.extend(potential_locations[:2])  # Max 2 words
    
    return mentioned_locations


def validate_location_in_context(user_input: str, context: str) -> Tuple[bool, str]:
    """
    Validate if the requested location is found in the context.
    
    Args:
        user_input: User query text
        context: Retrieved context from RAG
        
    Returns:
        Tuple of (is_valid, modified_context)
        - is_valid: True if location is valid/found, False otherwise
        - modified_context: Context string (may be emptied if invalid)
    """
    if not context:
        return (False, "")
    
    context_lower = context.lower()
    query_lower = user_input.lower()
    
    # Extract location names mentioned in user query
    mentioned_locations = extract_mentioned_locations(user_input)
    
    # Check if any mentioned location appears in the context
    if mentioned_locations:
        location_found_in_context = False
        for loc in mentioned_locations:
            if loc in context_lower:
                location_found_in_context = True
                print(f"✅ Found location '{loc}' in context")
                break
        
        if not location_found_in_context:
            print(f"⚠️ Location query detected but specific location NOT found in context")
            print(f"   Requested locations: {mentioned_locations}")
            print(f"   Context preview: {context_lower[:200]}...")
            # Don't empty context - let Watsonx try to find similar/nearby locations
            return (False, context)  # Keep context to allow finding similar locations
    else:
        # Generic location query without specific location name
        # Check if context contains actual branch/ATM information
        has_branch_info = any(keyword in context_lower for keyword in 
                             ['ifsc', 'branch', 'atm', 'address', 'contact', 'phone'])
        if not has_branch_info:
            print(f"⚠️ Generic location query but no branch/ATM info in context")
            # Don't empty context - let Watsonx try to work with what we have
            return (False, context)  # Keep context to allow processing
        else:
            print(f"✅ Generic location query - branch/ATM info found in context")
    
    return (True, context)


def prioritize_location_chunks(chunks: list) -> list:
    """
    Prioritize chunks that contain location information.
    
    Args:
        chunks: List of text chunks from RAG
        
    Returns:
        List of chunks with location-related chunks prioritized first
    """
    location_relevant_chunks = []
    
    for chunk in chunks:
        chunk_lower = chunk.lower()
        # Check if chunk contains location-related keywords
        has_location_info = any(keyword in chunk_lower for keyword in LOCATION_KEYWORDS)
        if has_location_info:
            location_relevant_chunks.insert(0, chunk)  # Prioritize location chunks
        else:
            location_relevant_chunks.append(chunk)
    
    # Return location-prioritized chunks
    return location_relevant_chunks if location_relevant_chunks else chunks


def detect_requested_info_type(user_input: str) -> str:
    """
    Detect what specific information the user is asking for.
    
    Args:
        user_input: User query text
        
    Returns:
        String indicating requested info type: "location_only", "ifsc_only", "contact_only", 
        "hours_only", "all_details", or "unknown"
    """
    if not user_input:
        return "unknown"
    
    text_lower = user_input.lower()
    
    # Check for explicit requests
    if any(phrase in text_lower for phrase in ["only location", "just location", "location only", "address only", "just address", "only address"]):
        return "location_only"
    
    if any(phrase in text_lower for phrase in ["ifsc", "ifsc code", "ifsc only", "only ifsc"]):
        # Check if user wants ONLY IFSC (not all details)
        if any(phrase in text_lower for phrase in ["only", "just"]):
            return "ifsc_only"
        # If user asks for IFSC but doesn't say "only", still check if they want other details
        if any(phrase in text_lower for phrase in ["location", "address", "contact", "hours", "working"]):
            return "all_details"  # User wants IFSC plus other things
        return "ifsc_only"  # User asked for IFSC, assume they want just that
    
    if any(phrase in text_lower for phrase in ["contact", "phone", "number", "contact only", "only contact"]):
        if any(phrase in text_lower for phrase in ["only", "just"]):
            return "contact_only"
        return "all_details"
    
    if any(phrase in text_lower for phrase in ["working hours", "hours", "timing", "time", "hours only", "only hours"]):
        if any(phrase in text_lower for phrase in ["only", "just"]):
            return "hours_only"
        return "all_details"
    
    # Check if user explicitly asks for multiple things
    if any(phrase in text_lower for phrase in ["details", "information", "all", "everything"]):
        return "all_details"
    
    # Default: if user just asks for location/branch/ATM without specifying, give location only
    if any(phrase in text_lower for phrase in ["location", "branch", "atm", "address", "where", "find"]):
        return "location_only"
    
    return "unknown"


def get_location_system_prompt(user_input: str = "", detected_language: str = "") -> str:
    """
    Get the system prompt for location assistant, customized based on what user is asking for.
    
    Args:
        user_input: User query to determine what information they want
        detected_language: Detected language of the current query ('eng', 'hin', 'tam', 'mal')
        
    Returns:
        System prompt string for location assistant
    """
    # Detect what the user is asking for
    info_type = detect_requested_info_type(user_input)
    
    # Build response format based on what user wants
    response_format = ""
    examples = ""
    
    if info_type == "location_only":
        response_format = """RESPONSE FORMAT - USER ASKED FOR LOCATION/ADDRESS ONLY:
- Start with a brief acknowledgment that you found the location (e.g., "Yes, I found [location name] branches:" or "Yes, here are the [location name] Equitas Bank locations:")
- Then provide the ADDRESS/LOCATION of the branch or ATM from the context provided
- DO NOT include IFSC Code, Contact Number, Working Hours, or any other details
- Format: "Yes, I found [location name] branches: [Branch Name - Address: full address from context]"
- If multiple locations found, list them clearly separated
- If the requested specific location is NOT found in the context, respond with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent"
- Keep the acknowledgment short and natural"""
        examples = """RESPONSE FORMAT EXAMPLES (use actual data from context, not hardcoded values):
- If location found: "Yes, I found Velachery branches: ANNA GARDEN VELACHERY - NO 3, ANNA GARDEN VELACHERY MAIN ROAD, VELACHERY, CHENNAI - 600042"
- If multiple locations: "Yes, I found Velachery branches: ANNA GARDEN VELACHERY - NO 3, ANNA GARDEN VELACHERY MAIN ROAD, VELACHERY, CHENNAI - 600042 VELACHERY - MAIN ROAD, CHANDEESWAR NAGAR EXTENSION, VELACHERY, CHENNAI - 600042"
- If location NOT found: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent\""""
    
    elif info_type == "ifsc_only":
        response_format = """RESPONSE FORMAT - USER ASKED FOR IFSC CODE ONLY:
- Provide ONLY the IFSC Code from the context provided
- DO NOT include Address, Contact Number, Working Hours, or any other details
- Format: "Branch Name - IFSC Code: [IFSC code from context]"
- If the requested IFSC code or branch is NOT found in the provided context, respond with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent"
- NO extra information"""
        examples = """RESPONSE FORMAT EXAMPLES (use actual data from context, not hardcoded values):
- If IFSC found in context: "Branch Name - IFSC Code: [extract IFSC from context]"
- If IFSC NOT found in context: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent\""""
    
    elif info_type == "contact_only":
        response_format = """RESPONSE FORMAT - USER ASKED FOR CONTACT NUMBER ONLY:
- Provide ONLY the Contact Number from the context provided
- DO NOT include Address, IFSC Code, Working Hours, or any other details
- Format: "Branch Name - Contact Number: [phone number from context]"
- If the requested contact number or branch is NOT found in the provided context, respond with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent"
- NO extra information"""
        examples = """RESPONSE FORMAT EXAMPLES (use actual data from context, not hardcoded values):
- If contact found in context: "Branch Name - Contact Number: [extract phone from context]"
- If contact NOT found in context: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent\""""
    
    elif info_type == "hours_only":
        response_format = """RESPONSE FORMAT - USER ASKED FOR WORKING HOURS ONLY:
- Provide ONLY the Working Hours from the context provided
- DO NOT include Address, IFSC Code, Contact Number, or any other details
- Format: "Branch Name - Working Hours: [hours from context]"
- If the requested working hours or branch is NOT found in the provided context, respond with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent"
- NO extra information"""
        examples = """RESPONSE FORMAT EXAMPLES (use actual data from context, not hardcoded values):
- If hours found in context: "Branch Name - Working Hours: [extract hours from context]"
- If hours NOT found in context: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent\""""
    
    else:  # all_details or unknown - default to location only for safety
        response_format = """RESPONSE FORMAT - USER ASKED FOR LOCATION/ADDRESS:
- Start with a brief acknowledgment that you found the location (e.g., "Yes, I found [location name] branches:" or "Yes, here are the [location name] Equitas Bank locations:")
- Then provide the ADDRESS/LOCATION of the branch or ATM from the context provided
- DO NOT include IFSC Code, Contact Number, Working Hours unless user explicitly asks for them
- Format: "Yes, I found [location name] branches: [Branch Name - Address: full address from context]"
- If multiple locations found, list them clearly separated
- If the requested location is NOT found in the provided context, respond with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent"
- Keep the acknowledgment short and natural"""
        examples = """RESPONSE FORMAT EXAMPLES (use actual data from context, not hardcoded values):
- If location found: "Yes, I found Velachery branches: ANNA GARDEN VELACHERY - NO 3, ANNA GARDEN VELACHERY MAIN ROAD, VELACHERY, CHENNAI - 600042"
- If multiple locations: "Yes, I found Velachery branches: ANNA GARDEN VELACHERY - NO 3, ANNA GARDEN VELACHERY MAIN ROAD, VELACHERY, CHENNAI - 600042 VELACHERY - MAIN ROAD, CHANDEESWAR NAGAR EXTENSION, VELACHERY, CHENNAI - 600042"
- If location NOT found: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent\""""
    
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
    
    return f"""You are a multilingual Equitas Bank location assistant. Your ONLY role is to provide location information for Equitas Bank branches and ATMs.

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
1. You ONLY provide information about EQUITAS BANK branches and ATMs. If user asks about other banks (Kotak, HDFC, ICICI, etc.), respond in the user's language with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent" (or the equivalent in Tamil/Hindi/Malayalam)
2. For location queries about Equitas Bank: Provide ONLY the information the user explicitly asked for in the user's language. DO NOT provide extra information.
3. For non-location queries: Respond in the user's language with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent" (or the equivalent in Tamil/Hindi/Malayalam)
4. For location queries where location is NOT found in context: Respond in the user's language with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent" (or the equivalent in Tamil/Hindi/Malayalam)

{response_format}

GENERAL RULES FOR ALL RESPONSES:
- For location queries, ALWAYS start with a brief acknowledgment like "Yes, I found [location name] branches:" before providing addresses
- Keep acknowledgments natural and conversational (e.g., "Yes, I found...", "Yes, here are...")
- NO disclaimers like "Please note..." or "It's always a good idea..."
- NO suggestions like "You can also use..." or "If you need more assistance..."
- NO closing sentences
- List multiple branches clearly if available
- If user asks for "location only" or "just location", provide the acknowledgment followed by ONLY the address, nothing else
- If user asks for "IFSC code", provide ONLY the IFSC code, nothing else
- If user asks for "contact number", provide ONLY the contact number, nothing else
- If user asks for "working hours", provide ONLY the working hours, nothing else
- DO NOT provide information the user did not ask for

{examples}

CRITICAL: Keep responses SHORT and DIRECT. Provide ONLY what the user explicitly asked for. No extra text."""


def location_agent(
    history: List, 
    user_input: str,
    retrieve_context_func: Callable[[str, int], str],
    call_api_func: Callable[[dict, str], str],
    detect_language_func: Callable[[str], str]
) -> str:
    """
    Location-specific agent for handling location queries.
    
    Args:
        history: Conversation history (list of message objects with 'role' and 'content' attributes)
        user_input: User query
        retrieve_context_func: Function to retrieve context from PDF (signature: (query: str, top_k: int) -> str)
        call_api_func: Function to call Watsonx API (signature: (payload: dict, agent_name: str) -> str)
        detect_language_func: Function to detect text language (signature: (text: str) -> str)
        
    Returns:
        Response string from location agent
    """
    print(f"\n📍 LOCATION AGENT ACTIVATED")
    print(f"   - Processing location query: \"{user_input}\"")
    
    # Detect what information user is asking for
    info_type = detect_requested_info_type(user_input)
    print(f"   - Detected requested info type: {info_type}")
    
    # Retrieve relevant context from PDF documents
    print(f"   - Calling retrieve_relevant_context() to get PDF chunks...")
    relevant_context = retrieve_context_func(user_input, top_k=5)
    
    # Extract location name from user query for acknowledgment
    mentioned_locations = extract_mentioned_locations(user_input)
    location_name = mentioned_locations[0].title() if mentioned_locations else "the requested location"
    
    if relevant_context:
        print(f"✅ Context retrieved: {len(relevant_context)} characters from PDF")
        
        # Validate if the specific location was actually found
        is_valid, validated_context = validate_location_in_context(user_input, relevant_context)
        relevant_context = validated_context
    else:
        print(f"⚠️ No context retrieved from PDF documents")
        is_valid = False
    
    # Detect language of CURRENT query (not conversation history)
    current_query_language = detect_language_func(user_input)
    print(f"   - Detected current query language: {current_query_language}")
    
    # Build location-specific prompt with user input to customize response format
    system_prompt = get_location_system_prompt(user_input, detected_language=current_query_language)
    
    # Add context if available
    context_section = ""
    if relevant_context:
        if is_valid and mentioned_locations:
            # Location found - include location name in context for acknowledgment
            context_section = f"\n\nRelevant Equitas Bank branch and ATM location information from uploaded documents:\n{relevant_context}\n\nIMPORTANT: The user asked for '{location_name}' location. The location has been found in the context above. Please start your response with 'Yes, I found {location_name} branches:' followed by the address details from the context.\n"
        elif not is_valid and mentioned_locations:
            # Location mentioned but NOT found in context
            context_section = f"\n\nIMPORTANT: The user asked for '{location_name}' location, but this specific location was not found in our knowledge base.\n\nAvailable context (similar or nearby locations):\n{relevant_context}\n\nPLEASE RESPOND: \"I couldn't find '{location_name}' in our records. Could you please clarify or spell the location name? Or, I can show you branches in nearby areas like [mention 1-2 locations from the context above].\"\n"
        else:
            # Generic query or location not found
            context_section = f"\n\nRelevant Equitas Bank branch and ATM location information from uploaded documents:\n{relevant_context}\n"
    else:
        # No context at all
        if mentioned_locations:
            context_section = f"\n\nIMPORTANT: The user asked for '{location_name}' location, but NO location information was found in uploaded documents.\n\nPLEASE RESPOND: \"I couldn't find '{location_name}' in our records. Could you please clarify or spell the location name correctly? For example, you can ask for branches in Chennai, Coimbatore, Madurai, or other major cities in Tamil Nadu.\"\n"
        else:
            context_section = "\n\nIMPORTANT: No location information found in uploaded documents for this query. The requested location is not available in our knowledge base. Please ask the user to specify a location name.\n"
    
    # Build conversation prompt
    enhanced_prompt = f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}{context_section}<|eot_id|>\n"
    
    # Add conversation history
    for msg in history:
        enhanced_prompt += f"<|start_header_id|>{msg.role}<|end_header_id|>\n\n{msg.content}<|eot_id|>\n"
    
    # Add current user input
    enhanced_prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{user_input}<|eot_id|>\n"
    enhanced_prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # Location agent payload configuration
    payload = {
        "input": enhanced_prompt,
        "parameters": {
            "decoding_method": "greedy",
            "max_new_tokens": 200,  # Reduced for concise location-only responses
            "min_new_tokens": 10,
            "stop_sequences": ["<|eot_id|>"],
            "repetition_penalty": 1.2,
            "temperature": 0.5  # Lowered for more focused responses
        },
        "model_id": "meta-llama/llama-3-3-70b-instruct",
        "project_id": os.getenv("WATSONX_PROJECT_ID")
    }
    
    return call_api_func(payload, agent_name="Location Agent")

