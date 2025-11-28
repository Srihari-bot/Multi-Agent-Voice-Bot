from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import requests
import os
from dotenv import load_dotenv
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import json
import base64
from io import BytesIO
import tempfile
import asyncio
import aiofiles
import PyPDF2
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
import re
from groq import Groq
from elevenlabs.client import ElevenLabs  # Only for TTS (Text-to-Speech)
from location import (
    is_location_query,
    extract_location_keywords,
    prioritize_location_chunks,
    get_location_system_prompt,
    validate_location_in_context,
    location_agent
)
from FAQ import (
    is_faq_query,
    faq_agent
)
from Product import (
    is_product_query,
    product_agent
)

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="Equitas Bank - Voice Bot API", version="1.0.0")

orchestrate_api_key=os.getenv("ORCHESTRATE_API_KEY")
orchestrate_TOKEN_ENDPOINT = os.getenv("ORCHESTRATE_TOKEN_ENDPOINT")
orchestrate_TOKEN_TTL_SECONDS = os.getenv("ORCHESTRATE_TOKEN_TTL_SECONDS")
orchestrate_AGENT_ID = os.getenv("ORCHESTRATE_AGENT_ID")
orchestrate_BASE_URL = os.getenv("ORCHESTRATE_BASE_URL")

# Initialize Groq Whisper STT
print("\n" + "="*80)
print("🚀 INITIALIZING GROQ WHISPER STT")
print("="*80)
whisper_api_key = os.getenv("WHISPER_API_KEY")
groq_client = None

if whisper_api_key:
    print(f"✅ Groq Whisper API key found (length: {len(whisper_api_key)} chars)")
    print("📡 Creating Groq client...")
    try:
        # Initialize the Groq client with API key
        groq_client = Groq(api_key=whisper_api_key)
        print("✅ Groq Whisper STT initialized successfully!")
        print("🎤 Ready to transcribe: English, Hindi, Tamil, Malayalam, and mixed languages")
    except Exception as e:
        print(f"❌ Error initializing Groq Whisper: {e}")
        import traceback
        traceback.print_exc()
        groq_client = None
else:
    print("⚠️ WHISPER_API_KEY not found in environment variables")
    print("   Please add WHISPER_API_KEY to your .env file")
print("="*80 + "\n")

# Initialize ElevenLabs TTS
print("\n" + "="*80)
print("🚀 INITIALIZING ELEVENLABS TTS")
print("="*80)
elevenlabs_tts_api_key = os.getenv("ELEVENLABS_API_KEY_TTS")
elevenlabs_tts_client = None

if elevenlabs_tts_api_key:
    print(f"✅ ElevenLabs TTS API key found (length: {len(elevenlabs_tts_api_key)} chars)")
    print("📡 Creating ElevenLabs TTS client...")
    try:
        # Initialize the ElevenLabs TTS client with API key
        elevenlabs_tts_client = ElevenLabs(api_key=elevenlabs_tts_api_key)
        print("✅ ElevenLabs TTS initialized successfully!")
        print("🔊 Ready for text-to-speech conversion")
    except Exception as e:
        print(f"❌ Error initializing ElevenLabs TTS: {e}")
        import traceback
        traceback.print_exc()
        elevenlabs_tts_client = None
else:
    print("⚠️ ELEVENLABS_API_KEY_TTS not found in environment variables")
    print("   Please add ELEVENLABS_API_KEY_TTS to your .env file")
print("="*80 + "\n")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
bot_name = "ava"
conversation_history = []
bearer_token = None

# RAG Components
chroma_client = None
embedding_model = None
text_splitter = None
pdf_collection = None

# Pydantic models
class Message(BaseModel):
    role: str
    content: str

class ConversationRequest(BaseModel):
    messages: List[Message]
    user_input: str

class SummaryRequest(BaseModel):
    email: str
    summary: str

class AuthRequest(BaseModel):
    api_key: str
    project_id: str

class PDFUploadResponse(BaseModel):
    success: bool
    message: str
    filename: str
    chunks_processed: int

class STTResponse(BaseModel):
    success: bool
    transcription: Optional[Dict[str, Any]]
    text: Optional[str]
    message: Optional[str]

class STTRequest(BaseModel):
    language_preference: Optional[str] = None  # "auto", "eng", "hin", "tam", "mal", or "mixed"

class TTSRequest(BaseModel):
    text: str

# Initialize RAG components on startup
@app.on_event("startup")
async def startup_event():
    global bearer_token, chroma_client, embedding_model, text_splitter, pdf_collection
    
    print("\n" + "="*80)
    print("🚀 STARTING VOICE BOT API")
    print("="*80)
    
    # Initialize authentication
    api_key = os.getenv("WATSONX_API_KEY")
    project_id = os.getenv("WATSONX_PROJECT_ID")
    
    if api_key and project_id:
        print("🔐 Authenticating with Watsonx...")
        bearer_token = get_bearer_token(api_key)
        if bearer_token:
            print("✅ Watsonx authentication successful!")
        else:
            print("❌ Watsonx authentication failed!")
    else:
        print("⚠️ Missing WATSONX_API_KEY or WATSONX_PROJECT_ID in environment variables")
    
    # Initialize RAG components
    try:
        print("\n📚 Initializing RAG components...")
        
        # Initialize ChromaDB
        chroma_client = chromadb.PersistentClient(path="./chroma_db")
        print("✅ ChromaDB initialized")
        
        # Initialize embedding model
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding model loaded")
        
        # Initialize text splitter with optimized settings for location data
        # Larger chunk size to preserve complete branch/ATM information
        # More overlap to ensure location context isn't split across chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,  # Increased to capture complete branch details
            chunk_overlap=300,  # Increased overlap for location continuity
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],  # Prefer splitting at paragraph boundaries
        )
        print("✅ Text splitter initialized")
        
        # Get or create collection
        pdf_collection = chroma_client.get_or_create_collection(
            name="pdf_documents",
            metadata={"hnsw:space": "cosine"}
        )
        print("✅ PDF collection ready")
        
        # Clear all documents on startup for fresh start
        try:
            # Get all document IDs first
            print("🔍 Checking existing documents in collection...")
            all_docs = pdf_collection.get()
            
            if all_docs and all_docs.get('ids') and len(all_docs['ids']) > 0:
                print(f"📊 Found {len(all_docs['ids'])} existing document(s) in collection")
                
                # Show unique filenames if available
                if all_docs.get('metadatas'):
                    unique_files = set()
                    for metadata in all_docs['metadatas']:
                        if metadata and 'filename' in metadata:
                            unique_files.add(metadata['filename'])
                    if unique_files:
                        print(f"📄 Files found: {', '.join(unique_files)}")
                
                # Delete all documents by their IDs
                pdf_collection.delete(ids=all_docs['ids'])
                print(f"✅ All PDF documents cleared on startup! ({len(all_docs['ids'])} documents removed)")
            else:
                print("ℹ️ No existing documents to clear (collection is already empty)")
                print("   📝 Note: Upload PDF files using the /upload-pdf endpoint to add documents")
        except Exception as e:
            print(f"ℹ️ No existing documents to clear: {e}")
        
        # Final collection status check
        try:
            final_check = pdf_collection.get()
            doc_count = len(final_check.get('ids', [])) if final_check and final_check.get('ids') else 0
            print(f"📊 Current collection status: {doc_count} document(s) in knowledge base")
        except Exception as e:
            print(f"⚠️ Could not check collection status: {e}")
        
        print("✅ RAG components initialized successfully!")
        
        # Auto-load PDFs from frontend directory if they exist
        print("\n" + "="*80)
        print("📄 AUTO-LOADING PDF FILES...")
        print("="*80)
        
        # List of PDFs to auto-load with their paths
        pdfs_to_load = [
            {
                "filename": "Equitas_Bank_TN_Complete.pdf",
                "paths": [
                    "../frontend/Equitas_Bank_TN_Complete.pdf",
                    "./frontend/Equitas_Bank_TN_Complete.pdf",
                    "frontend/Equitas_Bank_TN_Complete.pdf",
                    "C:/Equitas/frontend/Equitas_Bank_TN_Complete.pdf",
                    os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "Equitas_Bank_TN_Complete.pdf"),
                ]
            },
            {
                "filename": "FAQ.pdf",
                "paths": [
                    "../frontend/FAQ.pdf",
                    "./frontend/FAQ.pdf",
                    "frontend/FAQ.pdf",
                    "C:/Equitas/frontend/FAQ.pdf",
                    os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "FAQ.pdf"),
                ]
            },
            {
                "filename": "Product.pdf",
                "paths": [
                    "../frontend/Product.pdf",
                    "./frontend/Product.pdf",
                    "frontend/Product.pdf",
                    "C:/Equitas/frontend/Product.pdf",
                    os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "Product.pdf"),
                ]
            }
        ]
        
        pdfs_loaded = []
        
        for pdf_info in pdfs_to_load:
            pdf_filename = pdf_info["filename"]
            pdf_loaded_for_this_file = False
            
            for pdf_path in pdf_info["paths"]:
                try:
                    if os.path.exists(pdf_path):
                        print(f"\n✅ Found PDF at: {pdf_path}")
                        
                        # Check if this PDF is already in the collection
                        existing_docs = pdf_collection.get()
                        if existing_docs and existing_docs.get('metadatas'):
                            already_loaded = any(
                                meta.get('filename') == pdf_filename 
                                for meta in existing_docs['metadatas'] 
                                if meta
                            )
                            if already_loaded:
                                print(f"ℹ️ PDF '{pdf_filename}' already loaded in collection, skipping...")
                                pdfs_loaded.append(pdf_filename)
                                pdf_loaded_for_this_file = True
                                break
                        
                        # Extract and process PDF
                        print(f"📖 Loading PDF: {pdf_filename}...")
                        text_content = extract_text_from_pdf_file_path(pdf_path)
                        
                        if not text_content or len(text_content.strip()) < 100:
                            print("⚠️ WARNING: PDF contains very little text. May not be properly readable.")
                            continue
                        
                        # Process text into chunks
                        print(f"🔄 Processing text into chunks...")
                        chunks = process_pdf_text(text_content, pdf_filename)
                        
                        print(f"✅ PDF AUTO-LOADED SUCCESSFULLY!")
                        print(f"   - File: {pdf_filename}")
                        print(f"   - Text length: {len(text_content)} characters")
                        print(f"   - Chunks created: {len(chunks)}")
                        print(f"   - Average chunk size: {len(text_content) // len(chunks) if chunks else 0} characters")
                        
                        pdfs_loaded.append(pdf_filename)
                        pdf_loaded_for_this_file = True
                        break
                    else:
                        print(f"   - Not found: {pdf_path}")
                except Exception as e:
                    print(f"   ⚠️ Error loading {pdf_path}: {str(e)}")
                    continue
            
            if not pdf_loaded_for_this_file:
                print(f"\nℹ️ PDF '{pdf_filename}' not found in expected locations")
        
        if pdfs_loaded:
            print(f"\n✅ Successfully loaded {len(pdfs_loaded)} PDF(s): {', '.join(pdfs_loaded)}")
        else:
            print("\nℹ️ No PDF files found in expected locations")
            print("   💡 You can also upload PDF using the /upload-pdf endpoint")
        
        # Final status after auto-load
        try:
            final_check = pdf_collection.get()
            final_doc_count = len(final_check.get('ids', [])) if final_check and final_check.get('ids') else 0
            print(f"\n📊 FINAL COLLECTION STATUS: {final_doc_count} document(s) in knowledge base")
            if final_doc_count > 0 and final_check.get('metadatas'):
                unique_files = set()
                for metadata in final_check['metadatas']:
                    if metadata and 'filename' in metadata:
                        unique_files.add(metadata['filename'])
                if unique_files:
                    print(f"📄 Loaded PDF files: {', '.join(unique_files)}")
        except Exception as e:
            print(f"⚠️ Could not check final collection status: {e}")
        
        print("="*80)
    except Exception as e:
        print(f"❌ Error initializing RAG components: {e}")
    
    print("\n" + "="*80)
    print("🎉 VOICE BOT API IS READY!")
    print("="*80)
    print("📍 Backend running on: http://localhost:8000")
    print("📍 Frontend should be on: http://localhost:3000")
    print("🎤 Groq Whisper STT: " + ("✅ Ready" if groq_client else "❌ Not configured"))
    print("🔊 ElevenLabs TTS: " + ("✅ Ready" if elevenlabs_tts_client else "❌ Not configured"))
    print("🤖 Watsonx AI: " + ("✅ Ready" if bearer_token else "❌ Not configured"))
    print("="*80 + "\n")

@app.on_event("shutdown")
async def shutdown_event():
    print("\n" + "="*80)
    print("="*80)
    print("✅ Cleanup completed successfully")
    print("👋 Goodbye!")
    print("="*80 + "\n")

def get_bearer_token(api_key: str) -> Optional[str]:
    """Get bearer token for Watsonx API authentication"""
    url = "https://iam.cloud.ibm.com/identity/token"
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    data = f"apikey={api_key}&grant_type=urn:ibm:params:oauth:grant-type:apikey"

    try:
        response = requests.post(url, headers=headers, data=data)
        if response.status_code == 200:
            return response.json()["access_token"]
        else:
            print(f"Failed to retrieve access token: {response.text}")
            return None
    except Exception as e:
        print(f"Error getting bearer token: {e}")
        return None

def clean_ai_response(response_text: str) -> str:
    """Clean the AI response by removing template tags and unwanted text"""
    if not response_text:
        return response_text
    
    # Remove common template tags
    unwanted_patterns = [
        "assistant<|end_header_id|>",
        "<|start_header_id|>assistant<|end_header_id|>",
        "<|eot_id|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "**",
        "assistant<|end_header_id|>\n\n",
        "assistant<|end_header_id|>\n",
    ]
    
    cleaned_response = response_text
    for pattern in unwanted_patterns:
        cleaned_response = cleaned_response.replace(pattern, "")
    
    # Remove leading/trailing whitespace and newlines
    cleaned_response = cleaned_response.strip()
    
    # Remove any leading periods or incomplete sentences
    if cleaned_response.startswith('. '):
        cleaned_response = cleaned_response[2:]
    
    
    # Ensure the response starts with a proper sentence
    if cleaned_response and not cleaned_response[0].isupper():
        # Try to find the first complete sentence
        sentences = cleaned_response.split('. ')
        if len(sentences) > 1:
            # Take the first complete sentence
            cleaned_response = sentences[0] + '.'
        else:
            # Capitalize the first letter if it's not already
            cleaned_response = cleaned_response[0].upper() + cleaned_response[1:]
    
    return cleaned_response

# ============================================================================
# AGENT ORCHESTRATION SYSTEM
# ============================================================================

def identify_intent(user_input: str, history: List[Message] = None) -> str:
    """
    Identify user intent from the query.
    
    Args:
        user_input: User query text
        history: Optional conversation history
        
    Returns:
        Intent string: "location", "general", "greeting", etc.
    """
    if not user_input:
        return "general"
    
    user_input_lower = user_input.lower().strip()
    
    # PRIORITY ORDER: Check intents in order of specificity
    # Product queries have strong keywords and should be checked first
    # This ensures "What are the latest offers on products" goes to PRODUCT, not LOCATION/FAQ
    
    # 1. Check for product intent FIRST (most specific with strong keywords)
    if is_product_query(user_input):
        return "product"
    
    # 2. Check for location intent (location queries have specific keywords)
    if is_location_query(user_input):
        return "location"
    
    # 3. Check for FAQ intent (less specific, catch-all for general questions)
    if is_faq_query(user_input):
        return "faq"
    
    # Only treat as greeting if it's a PURE greeting (no other queries)
    # Check if query is ONLY a greeting (very short, just greeting words)
    if is_greeting_query(user_input):
        # Check if it's a pure greeting (just greeting words, no location/faq/product keywords)
        text_lower = user_input.lower().strip()
        has_other_query = (
            is_location_query(user_input) or 
            is_faq_query(user_input) or 
            is_product_query(user_input) or
            len(text_lower.split()) > 5  # If query has many words, likely not just greeting
        )
        if not has_other_query:
            return "greeting"
    
    # Add more intent detection here as needed
    # Example: if "balance" in user_input_lower or "account" in user_input_lower:
    #     return "account"
    
    # Default to general intent
    return "general"


def main_agent(history: List[Message], user_input: str) -> str:
    """
    Main agent - routes location queries to location agent, handles other queries.
    
    Args:
        history: Conversation history
        user_input: User query
        
    Returns:
        Response string from location agent (if location query) or main agent (for general queries)
    """
    global bearer_token
    
    print(f"\n💬 MAIN AGENT ACTIVATED")
    print(f"   - Processing query: \"{user_input}\"")
    
    # Check if this is a location query - if yes, route to location agent
    if is_location_query(user_input):
        print(f"   - Location query detected - routing to LOCATION AGENT")
        print(f"   - Main agent delegates to location agent for handling")
        return location_agent(history, user_input, retrieve_location_context, call_watsonx_api, detect_text_language)
    
    # Check if this is an FAQ query - if yes, route to FAQ agent
    if is_faq_query(user_input):
        print(f"   - FAQ query detected - routing to FAQ AGENT")
        print(f"   - Main agent delegates to FAQ agent for handling")
        return faq_agent(history, user_input, retrieve_faq_context, call_watsonx_api, detect_text_language)
    
    # Check if this is a product query - if yes, route to product agent
    if is_product_query(user_input):
        print(f"   - Product query detected - routing to PRODUCT AGENT")
        print(f"   - Main agent delegates to product agent for handling")
        return product_agent(history, user_input, retrieve_product_context, call_watsonx_api, detect_text_language)
    
    # For non-location, non-FAQ, non-product queries, handle as general banking query
    print(f"   - General query - handling as general banking query")
    
    # Retrieve relevant context
    print(f"   - Calling retrieve_relevant_context() to get PDF chunks...")
    relevant_context = retrieve_relevant_context(user_input, top_k=5)
    
    if relevant_context:
        print(f"✅ Context retrieved: {len(relevant_context)} characters from PDF")
    else:
        print(f"⚠️ No context retrieved from PDF documents")
    
    # Check if this query has location-related content (even if not routed to location_agent)
    # This handles cases where general context might include location information
    query_has_location_content = any(keyword in user_input.lower() for keyword in ['branch', 'atm', 'location', 'address', 'near', 'nearby'])
    context_has_location_content = relevant_context and any(keyword in relevant_context.lower() for keyword in ['branch', 'atm', 'address', 'ifsc', 'contact'])
    
    # Validate location if location content is detected
    location_is_valid = True  # Default to True for non-location queries
    if query_has_location_content and relevant_context:
        print(f"   - Location query detected - validating location in context...")
        location_is_valid, validated_context = validate_location_in_context(user_input, relevant_context)
        
        if location_is_valid:
            print(f"   ✅ Location validated: Requested location found in context")
            relevant_context = validated_context
        else:
            print(f"   ⚠️ Location not found: Requested location not available in context")
            relevant_context = validated_context  # May be empty if location not found
    
    # Detect language of CURRENT query (not conversation history)
    current_query_language = detect_text_language(user_input)
    print(f"   - Detected current query language: {current_query_language}")
    
    # Use location-specific prompt if query or context has location information
    if query_has_location_content or context_has_location_content:
        print(f"   - Location content detected in query or context - using LOCATION SYSTEM PROMPT")
        system_prompt = get_location_system_prompt(user_input, detected_language=current_query_language)
    else:
        # Determine language instruction based on detected language
        language_instruction = ""
        if current_query_language == 'tam':
            language_instruction = "🚨 CRITICAL: The CURRENT user query is in TAMIL (தமிழ்). You MUST respond ONLY in Tamil. IGNORE any previous conversation language. Respond in Tamil now."
        elif current_query_language == 'hin':
            language_instruction = "🚨 CRITICAL: The CURRENT user query is in HINDI (हिंदी). You MUST respond ONLY in Hindi. IGNORE any previous conversation language. Respond in Hindi now."
        elif current_query_language == 'mal':
            language_instruction = "🚨 CRITICAL: The CURRENT user query is in MALAYALAM (മലയാളം). You MUST respond ONLY in Malayalam. IGNORE any previous conversation language. Respond in Malayalam now."
        elif current_query_language == 'eng':
            language_instruction = "🚨 CRITICAL: The CURRENT user query is in ENGLISH. You MUST respond ONLY in English. IGNORE any previous conversation language. Respond in English now."
        else:
            language_instruction = "🚨 CRITICAL: Respond in the SAME LANGUAGE as the CURRENT user query. If the user asks in Tamil, answer in Tamil. If English, answer in English. If Hindi, answer in Hindi. If Malayalam, answer in Malayalam. IGNORE conversation history language - match ONLY the current query's language."
        
        # Build general system prompt
        system_prompt = f"""You are a multilingual Equitas Bank assistant. Help customers with their banking queries.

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

CRITICAL RULES:
1. If the query is about branch/ATM locations: Respond in the user's language with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent" (or the equivalent in Tamil/Hindi/Malayalam)
2. For other queries: Provide helpful, concise responses based on the context provided in the user's language.
3. If you cannot answer from the context: Respond in the user's language with EXACTLY: "Sorry, I can't assist with this query. Please wait, I'll connect you to our human agent" (or the equivalent in Tamil/Hindi/Malayalam)

Keep responses SHORT and DIRECT."""
    
    # Add context if available
    context_section = ""
    
    # Extract mentioned locations for better error messages
    from location import extract_mentioned_locations
    mentioned_locations = extract_mentioned_locations(user_input) if query_has_location_content else []
    location_name = mentioned_locations[0].title() if mentioned_locations else "the requested location"
    
    if relevant_context:
        # If location query and location was validated
        if query_has_location_content and location_is_valid:
            context_section = f"\n\nRelevant Equitas Bank branch and ATM location information from uploaded documents:\n{relevant_context}\n\nIMPORTANT: The user asked for '{location_name}' location. The location has been found in the context above. Please provide the address details from the context.\n"
        elif query_has_location_content and not location_is_valid and mentioned_locations:
            # Location mentioned but NOT found
            context_section = f"\n\nIMPORTANT: The user asked for '{location_name}' location, but this specific location was not found in our knowledge base.\n\nAvailable context (similar or nearby locations):\n{relevant_context}\n\nPLEASE RESPOND: \"I couldn't find '{location_name}' in our records. Could you please clarify or spell the location name? Or, I can show you branches in nearby areas like [mention 1-2 locations from the context if available].\"\n"
        else:
            context_section = f"\n\nRelevant information from uploaded documents:\n{relevant_context}\n"
    elif query_has_location_content:
        # Location query but no context at all
        if mentioned_locations:
            context_section = f"\n\nIMPORTANT: The user asked for '{location_name}' location, but NO location information was found in uploaded documents.\n\nPLEASE RESPOND: \"I couldn't find '{location_name}' in our records. Could you please clarify or spell the location name correctly? For example, you can ask for branches in Chennai, Coimbatore, Madurai, or other major cities in Tamil Nadu.\"\n"
        else:
            context_section = f"\n\nIMPORTANT: No location information found. Please ask the user to specify a location name.\n"
    
    # Build conversation prompt
    enhanced_prompt = f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}{context_section}<|eot_id|>\n"
    
    # Add conversation history
    for msg in history:
        enhanced_prompt += f"<|start_header_id|>{msg.role}<|end_header_id|>\n\n{msg.content}<|eot_id|>\n"
    
    # Add current user input
    enhanced_prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{user_input}<|eot_id|>\n"
    enhanced_prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # General agent payload configuration
    payload = {
        "input": enhanced_prompt,
        "parameters": {
            "decoding_method": "greedy",
            "max_new_tokens": 300,  # More tokens for general queries
            "min_new_tokens": 10,
            "stop_sequences": ["<|eot_id|>"],
            "repetition_penalty": 1.2,
            "temperature": 0.7  # Slightly higher for more natural responses
        },
        "model_id": "meta-llama/llama-3-3-70b-instruct",
        "project_id": os.getenv("WATSONX_PROJECT_ID")
    }
    
    return call_watsonx_api(payload, agent_name="Main Agent")


def call_watsonx_api(payload: dict, agent_name: str = "Agent") -> str:
    """
    Make API call to Watsonx with given payload.
    
    Args:
        payload: Watsonx API payload
        agent_name: Name of the agent making the call (for logging)
        
    Returns:
        Response string from Watsonx API
    """
    global bearer_token
    
    if not bearer_token:
        return "Error: Not authenticated with Watsonx API"
    
    url = "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation?version=2023-05-29"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {bearer_token}"
    }
    
    try:
        print(f"   - {agent_name}: Sending request to Watsonx API...")
        response = requests.post(url, headers=headers, json=payload)
        
        if response.status_code == 200:
            response_data = response.json()
            if "results" in response_data and response_data["results"]:
                raw_response = response_data["results"][0]["generated_text"]
                cleaned_response = clean_ai_response(raw_response)
                print(f"✅ {agent_name}: Watsonx response received and cleaned")
                print(f"   - Response length: {len(cleaned_response)} characters")
                print(f"   - Response preview: {cleaned_response[:150]}...")
                print(f"📚 {agent_name} RESPONSE COMPLETE\n")
                return cleaned_response
            else:
                print(f"❌ {agent_name}: Error - 'generated_text' not found in Watsonx response")
                return "Error: 'generated_text' not found in the response."
        else:
            print(f"❌ {agent_name}: Error - Watsonx API returned status {response.status_code}")
            print(f"   - Response: {response.text[:200]}")
            return f"Error: Failed to fetch response from Watsonx.ai. Status code: {response.status_code}"
    except Exception as e:
        print(f"❌ {agent_name}: Exception calling Watsonx API: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"Error: {str(e)}"


def orchestrate_agent(history: List[Message], user_input: str) -> str:
    """
    Main orchestration function that routes queries to appropriate agents based on intent.
    
    Args:
        history: Conversation history
        user_input: User query
        
    Returns:
        Response string from the appropriate agent
    """
    print(f"\n{'='*80}")
    print(f"🎯 AGENT ORCHESTRATION")
    print(f"{'='*80}")
    print(f"   - User input: \"{user_input}\"")
    
    # Identify intent
    intent = identify_intent(user_input, history)
    print(f"   - Detected intent: {intent.upper()}")
    
    # Route to appropriate agent
    if intent == "location":
        print(f"   - Routing to: LOCATION AGENT")
        print(f"{'='*80}")
        return location_agent(history, user_input, retrieve_location_context, call_watsonx_api, detect_text_language)
    elif intent == "faq":
        print(f"   - Routing to: FAQ AGENT")
        print(f"{'='*80}")
        return faq_agent(history, user_input, retrieve_faq_context, call_watsonx_api, detect_text_language)
    elif intent == "product":
        print(f"   - Routing to: PRODUCT AGENT")
        print(f"{'='*80}")
        return product_agent(history, user_input, retrieve_product_context, call_watsonx_api, detect_text_language)
    elif intent == "greeting":
        # Greeting is not an agent - just return welcome message directly
        print(f"   - Detected greeting - returning welcome message")
        print(f"{'='*80}")
        return get_greeting_message()
    else:
        print(f"   - Routing to: MAIN AGENT")
        print(f"{'='*80}")
        return main_agent(history, user_input)


def get_watsonx_response(history: List[Message], user_input: str) -> str:
    """
    Main entry point for Watsonx API calls.
    Routes through orchestration system to appropriate agent.
    
    Args:
        history: Conversation history
        user_input: User query
        
    Returns:
        Response string from appropriate agent
    """
    return orchestrate_agent(history, user_input)

def get_conversation_summary(conversation_history: List[Message]) -> str:
    """Generate a summary of the conversation using Watsonx"""
    if not conversation_history:
        return "No conversation to summarize."
    
    # Format conversation for summary
    conversation_text = "\n".join([f"{msg.role}: {msg.content}" for msg in conversation_history])
    
    # Create summary prompt
    summary_prompt = f"""Please provide a concise summary of the following conversation:

{conversation_text}

Summary:"""
    
    # Get summary from Watsonx
    try:
        summary = get_watsonx_response([], summary_prompt)
        return summary
    except Exception as e:
        return f"Error generating summary: {str(e)}"


def clean_pdf_text(text: str) -> str:
    """Clean extracted PDF text by removing common boilerplate headers, footers, and unwanted content"""
    if not text:
        return text
    
    # Common boilerplate patterns to remove
    boilerplate_patterns = [
        # Page numbers
        r'Page \d+ of \d+',
        r'\d+\s*/\s*\d+',
        r'^\d+$',
        # Corporate address patterns (common in Equitas Bank documents)
        r'Equitas\s+Small\s+Finance\s+Bank\s+Limited',
        r'Equitas\s+Bank',
        r'Registered\s+Office:.*?Chennai',
        r'Corporate\s+Office:.*?Chennai',
        # Common header/footer text
        r'CONFIDENTIAL',
        r'INTERNAL USE ONLY',
        r'Document Classification',
        # Date patterns that might repeat
        r'^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\s*$',
        # Repeated separators
        r'^[-=_]{3,}$',
        r'^[•\-\*]{3,}$',
    ]
    
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        
        # Skip empty lines
        if not line:
            cleaned_lines.append('')
            continue
        
        # Check if line matches boilerplate patterns
        is_boilerplate = False
        for pattern in boilerplate_patterns:
            if re.search(pattern, line, re.IGNORECASE):
                is_boilerplate = True
                break
        
        # Skip very short lines that are likely page numbers or separators
        if len(line) <= 3 and line.isdigit():
            continue
        
        if not is_boilerplate:
            cleaned_lines.append(line)
    
    # Join lines back and clean up multiple spaces/newlines
    cleaned_text = '\n'.join(cleaned_lines)
    
    # Remove excessive whitespace
    cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)  # Max 2 consecutive newlines
    cleaned_text = re.sub(r' {2,}', ' ', cleaned_text)  # Multiple spaces to single space
    
    return cleaned_text.strip()

def extract_text_from_pdf_file_path(file_path: str) -> str:
    """Extract text from PDF file using file path and clean it"""
    try:
        print(f"📂 Reading PDF from file path: {file_path}")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found at: {file_path}")
        
        with open(file_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            page_count = len(pdf_reader.pages)
            print(f"   - PDF has {page_count} page(s)")
            
            for page_num, page in enumerate(pdf_reader.pages, 1):
                page_text = page.extract_text() + "\n"
                text += page_text
                if page_num % 50 == 0:  # Progress every 50 pages
                    print(f"   - Processed {page_num}/{page_count} pages...")
            
            print(f"   - Extraction complete: {page_count} pages processed")
        
        # Clean the extracted text
        cleaned_text = clean_pdf_text(text)
        
        print(f"📄 PDF extracted: {len(text)} characters")
        print(f"🧹 PDF cleaned: {len(cleaned_text)} characters")
        print(f"📊 Removed: {len(text) - len(cleaned_text)} characters of boilerplate")
        
        return cleaned_text
    except Exception as e:
        print(f"❌ Error extracting text from PDF file: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

def extract_text_from_pdf(pdf_file: UploadFile) -> str:
    """Extract text from uploaded PDF file and clean it"""
    try:
        pdf_reader = PyPDF2.PdfReader(BytesIO(pdf_file.file.read()))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        
        # Clean the extracted text
        cleaned_text = clean_pdf_text(text)
        
        print(f"📄 PDF extracted: {len(text)} characters")
        print(f"🧹 PDF cleaned: {len(cleaned_text)} characters")
        print(f"📊 Removed: {len(text) - len(cleaned_text)} characters of boilerplate")
        
        return cleaned_text
    except Exception as e:
        print(f"❌ Error extracting text from PDF: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"Error extracting text from PDF: {str(e)}")

def process_pdf_text(text: str, filename: str) -> List[str]:
    """Process PDF text into chunks for vector storage"""
    try:
        print(f"📝 Processing PDF text for: {filename}")
        print(f"   - Input text length: {len(text)} characters")
        
        # Split text into chunks
        print(f"   - Splitting text into chunks...")
        chunks = text_splitter.split_text(text)
        print(f"   - Created {len(chunks)} chunk(s)")
        
        if chunks:
            print(f"   - Chunk size range: {min(len(c) for c in chunks)} - {max(len(c) for c in chunks)} characters")
            print(f"   - Average chunk size: {sum(len(c) for c in chunks) // len(chunks)} characters")
        
        # Generate embeddings and store in ChromaDB
        print(f"   - Generating embeddings for {len(chunks)} chunk(s)...")
        embeddings = embedding_model.encode(chunks)
        print(f"   - Embeddings shape: {embeddings.shape}")
        
        # Prepare documents for storage
        print(f"   - Preparing documents for storage...")
        documents = []
        metadatas = []
        ids = []
        
        for i, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "filename": filename,
                "chunk_index": i,
                "source": "pdf",
                "uploaded_at": datetime.now().isoformat()
            })
            ids.append(f"{filename}_{i}")
        
        # Add to collection
        print(f"   - Adding {len(documents)} document(s) to ChromaDB collection...")
        pdf_collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings.tolist()
        )
        print(f"   ✅ Successfully stored {len(documents)} document(s) in collection")
        
        # Verify storage
        try:
            verification = pdf_collection.get(ids=ids[:min(5, len(ids))])
            verified_count = len(verification.get('ids', [])) if verification else 0
            print(f"   - Verification: {verified_count} of {len(ids)} document(s) verified in collection")
        except Exception as e:
            print(f"   ⚠️ Verification check failed (non-critical): {e}")
        
        return chunks
    except Exception as e:
        print(f"   ❌ Error processing PDF: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")

def retrieve_location_context(query: str, top_k: int = 5) -> str:
    """Retrieve relevant context from location PDF (Equitas_Bank_TN_Complete.pdf) for location queries"""
    return retrieve_relevant_context_by_filename(query, "Equitas_Bank_TN_Complete.pdf", top_k)


def retrieve_faq_context(query: str, top_k: int = 7) -> str:
    """Retrieve relevant context from FAQ PDF (FAQ.pdf) for FAQ queries"""
    return retrieve_relevant_context_by_filename(query, "FAQ.pdf", top_k)


def retrieve_product_context(query: str, top_k: int = 6) -> str:
    """Retrieve relevant context from Product PDF (Product.pdf) for product queries"""
    return retrieve_relevant_context_by_filename(query, "Product.pdf", top_k)


def retrieve_relevant_context(query: str, top_k: int = 5) -> str:
    """Retrieve relevant context from all PDF documents (general purpose)"""
    try:
        if not pdf_collection:
            print("⚠️ PDF collection not initialized - cannot retrieve context")
            return ""
        
        print(f"\n🔍 RAG CONTEXT RETRIEVAL")
        print(f"   - User query: \"{query}\"")
        print(f"   - Top K: {top_k}")
        
        # Check collection status first
        try:
            collection_check = pdf_collection.get()
            total_docs = len(collection_check.get('ids', [])) if collection_check and collection_check.get('ids') else 0
            print(f"   - Documents in collection: {total_docs}")
            
            if total_docs == 0:
                print("   ⚠️ WARNING: Collection is empty - no PDF documents available for retrieval")
                print("   📝 Upload PDF files using /upload-pdf endpoint to enable RAG")
                return ""
        except Exception as e:
            print(f"   ⚠️ Could not check collection status: {e}")
        
        # Enhance query with location keywords for better retrieval
        enhanced_query = extract_location_keywords(query)
        
        # Generate query embedding
        print(f"   - Generating query embedding...")
        query_embedding = embedding_model.encode([enhanced_query])
        print(f"   - Embedding shape: {query_embedding.shape}")
        
        # Search for similar documents
        print(f"   - Searching for similar documents (top {top_k})...")
        results = pdf_collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k
        )
        
        if results['documents'] and results['documents'][0]:
            # Combine relevant chunks with metadata
            relevant_chunks = results['documents'][0]
            
            # Filter and prioritize chunks that contain location information (using location module)
            final_chunks = prioritize_location_chunks(relevant_chunks)
            
            # Combine chunks with clear separators
            context = "\n\n---\n\n".join(final_chunks)
            
            print(f"   ✅ Retrieved {len(final_chunks)} relevant chunk(s) from PDF documents")
            print(f"   📊 Context length: {len(context)} characters")
            print(f"   📝 Context preview (first 200 chars): {context[:200]}...")
            print(f"🔍 RAG RETRIEVAL COMPLETE\n")
            
            return context
        else:
            print("   ⚠️ No relevant documents found in PDF collection")
            print(f"   💡 Tip: Try rephrasing query or upload more relevant PDF documents")
            print(f"🔍 RAG RETRIEVAL COMPLETE (no results)\n")
            return ""
    except Exception as e:
        print(f"❌ Error retrieving context: {e}")
        import traceback
        traceback.print_exc()
        return ""


def retrieve_relevant_context_by_filename(query: str, target_filename: str, top_k: int = 5) -> str:
    """Retrieve relevant context from a specific PDF file by filename"""
    try:
        if not pdf_collection:
            print("⚠️ PDF collection not initialized - cannot retrieve context")
            return ""
        
        print(f"\n🔍 RAG CONTEXT RETRIEVAL (Filtered by: {target_filename})")
        print(f"   - User query: \"{query}\"")
        print(f"   - Target PDF: {target_filename}")
        print(f"   - Top K: {top_k}")
        
        # Check collection status first
        try:
            collection_check = pdf_collection.get()
            total_docs = len(collection_check.get('ids', [])) if collection_check and collection_check.get('ids') else 0
            print(f"   - Total documents in collection: {total_docs}")
            
            if total_docs == 0:
                print("   ⚠️ WARNING: Collection is empty - no PDF documents available for retrieval")
                print("   📝 Upload PDF files using /upload-pdf endpoint to enable RAG")
                return ""
        except Exception as e:
            print(f"   ⚠️ Could not check collection status: {e}")
        
        # Enhance query (use location keywords for location PDF, general for FAQ)
        if "Equitas_Bank_TN_Complete.pdf" in target_filename:
            enhanced_query = extract_location_keywords(query)
        else:
            enhanced_query = query
        
        # Generate query embedding
        print(f"   - Generating query embedding...")
        query_embedding = embedding_model.encode([enhanced_query])
        print(f"   - Embedding shape: {query_embedding.shape}")
        
        # Search for similar documents (get more results, then filter by filename)
        print(f"   - Searching for similar documents (top {top_k * 2})...")
        results = pdf_collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k * 2  # Get more results to filter by filename
        )
        
        if results['documents'] and results['documents'][0] and results['metadatas']:
            # Filter chunks by target filename
            filtered_chunks = []
            filtered_metadatas = results['metadatas'][0]
            
            for i, metadata in enumerate(filtered_metadatas):
                if metadata and metadata.get('filename') == target_filename:
                    filtered_chunks.append(results['documents'][0][i])
            
            # Limit to top_k after filtering
            final_chunks = filtered_chunks[:top_k]
            
            if final_chunks:
                # For location PDF, prioritize location chunks
                if "Equitas_Bank_TN_Complete.pdf" in target_filename:
                    final_chunks = prioritize_location_chunks(final_chunks)
                
                # Combine chunks with clear separators
                context = "\n\n---\n\n".join(final_chunks)
                
                print(f"   ✅ Retrieved {len(final_chunks)} relevant chunk(s) from {target_filename}")
                print(f"   📊 Context length: {len(context)} characters")
                print(f"   📝 Context preview (first 200 chars): {context[:200]}...")
                print(f"🔍 RAG RETRIEVAL COMPLETE\n")
                
                return context
            else:
                print(f"   ⚠️ No chunks found from {target_filename} in collection")
                print(f"   💡 Ensure {target_filename} is uploaded to the knowledge base")
                print(f"🔍 RAG RETRIEVAL COMPLETE (no results)\n")
                return ""
        else:
            print("   ⚠️ No relevant documents found in PDF collection")
            print(f"   💡 Tip: Try rephrasing query or upload more relevant PDF documents")
            print(f"🔍 RAG RETRIEVAL COMPLETE (no results)\n")
            return ""
    except Exception as e:
        print(f"❌ Error retrieving context: {e}")
        import traceback
        traceback.print_exc()
        return ""

# API Routes
@app.get("/")
async def root():
    return {"message": "Voice Bot API is running!"}

@app.get("/status")
async def get_status():
    global bearer_token
    return {
        "authenticated": bearer_token is not None,
        "message_count": len(conversation_history),
        "bot_name": bot_name
    }

@app.post("/authenticate")
async def authenticate(request: AuthRequest):
    global bearer_token
    bearer_token = get_bearer_token(request.api_key)
    
    if bearer_token:
        # Set environment variables for this session
        os.environ["WATSONX_API_KEY"] = request.api_key
        os.environ["WATSONX_PROJECT_ID"] = request.project_id
        return {"success": True, "message": "Authentication successful!"}
    else:
        raise HTTPException(status_code=401, detail="Authentication failed")

def detect_text_language(text: str) -> str:
    """
    Detect the primary language/script used in the text.
    Returns: 'eng', 'hin', 'tam', 'mal', or 'unknown'
    """
    if not text or len(text.strip()) == 0:
        return 'unknown'
    
    # Count characters by script
    eng_count = 0
    hin_count = 0
    tam_count = 0
    mal_count = 0
    
    for char in text:
        code_point = ord(char)
        
        # English/Latin (basic ASCII letters and numbers)
        if (0x0020 <= code_point <= 0x007E) or (0x0041 <= code_point <= 0x005A) or (0x0061 <= code_point <= 0x007A) or (0x0030 <= code_point <= 0x0039):
            eng_count += 1
        # Devanagari (Hindi) range: \u0900-\u097F
        elif 0x0900 <= code_point <= 0x097F:
            hin_count += 1
        # Tamil range: \u0B80-\u0BFF
        elif 0x0B80 <= code_point <= 0x0BFF:
            tam_count += 1
        # Malayalam range: \u0D00-\u0D7F
        elif 0x0D00 <= code_point <= 0x0D7F:
            mal_count += 1
    
    # Determine primary script based on character counts
    script_counts = {
        'eng': eng_count,
        'hin': hin_count,
        'tam': tam_count,
        'mal': mal_count
    }
    
    # If text is mostly English (no other scripts detected), return English
    if eng_count > 0 and hin_count == 0 and tam_count == 0 and mal_count == 0:
        return 'eng'
    
    # Find the script with the highest count
    max_script = max(script_counts, key=script_counts.get)
    
    # Only return a script if it has significant presence (at least 2 characters)
    if script_counts[max_script] >= 2:
        return max_script
    
    # Default to English if mostly ASCII characters
    if eng_count > 0:
        return 'eng'
    
    return 'unknown'

def is_noise_only_query(text: str) -> bool:
    """Check if the query is only background noise/STT artifacts, not a real user query"""
    if not text or len(text.strip()) == 0:
        return True
    
    text_lower = text.lower().strip()
    
    # Noise patterns that should be rejected
    noise_patterns = [
        # Wind/air patterns
        r'^\(wind.*\)$',
        r'^wind.*blowing',
        r'^\(wind blowing\)',
        r'^blowing wind',
        # Background noise patterns
        r'^\(.*noise.*\)$',
        r'^\(.*background.*\)$',
        r'^\(.*music.*\)$',
        r'^\(.*traffic.*\)$',
        r'^\(.*mechanical.*\)$',
        r'^\(.*crosstalk.*\)$',
        r'^\(.*rushing water.*\)$',
        r'^\(.*people.*\)$',
        r'^\(.*chatter.*\)$',
        r'^\(.*talking.*\)$',
        # CRITICAL: Add new noise patterns
        r'^\(.*static.*\)$',
        r'^\(.*hissing.*\)$',
        r'^\(.*static hissing.*\)$',
        r'^\(.*computer.*\)$',
        r'^\(.*beeping.*\)$',
        r'^\(.*computer beeping.*\)$',
        r'^\(.*electronic.*\)$',
        r'^\(.*buzzing.*\)$',
        r'^\(.*humming.*\)$',
        r'^\(.*whirring.*\)$',
        # Double parentheses patterns (STT artifacts)
        r'^\(\(.*\)\)$',  # Double parentheses like ((text))
        r'^\(\(.*\)$',    # Starting with double parentheses
        r'^\(.*\)\)$',    # Ending with double parentheses
        # Specific foreign language STT artifacts
        r'.*balon.*pelancongan.*digerakkan.*',  # Specific pattern from image
        r'^\(.*balon.*\)',  # Balon in parentheses
        r'^\(.*pelancongan.*\)',  # Pelancongan in parentheses
        r'^\(.*digerakkan.*\)',  # Digerakkan in parentheses
        # Very short patterns that are likely noise
        r'^\([^)]{1,20}\)$',  # Any text in parentheses with 1-20 chars
        r'^\(\([^)]{1,30}\)\)$',  # Double parentheses with 1-30 chars
        # Single words that are noise indicators
        r'^(noise|wind|blowing|traffic|background|music|silence|static|hissing|beeping|computer|buzzing|humming|whirring|electronic)$',
    ]
    
    # Check if text matches any noise pattern
    for pattern in noise_patterns:
        if re.search(pattern, text_lower):
            return True
    
    # Check if text is only parentheses with content (likely STT noise marker)
    if re.match(r'^\([^)]+\)$', text_lower) and len(text_lower) < 50:
        return True
    
    # Check for double parentheses (STT artifacts)
    if re.match(r'^\(\([^)]+\)\)$', text_lower):
        return True
    
    # Check for specific foreign language noise patterns
    if 'balon' in text_lower and 'pelancongan' in text_lower:
        return True
    if 'balon' in text_lower and 'digerakkan' in text_lower:
        return True
    
    # Check if text is too short and contains only noise keywords
    if len(text_lower.split()) <= 2:
        noise_keywords = ['wind', 'blowing', 'noise', 'background', 'traffic', 'music', 'static', 
                         'hissing', 'beeping', 'computer', 'buzzing', 'humming', 'whirring', 'electronic']
        if any(keyword in text_lower for keyword in noise_keywords):
            return True
    
    return False

def get_greeting_message() -> str:
    """Get the welcome greeting message"""
    return "Hello! Welcome to Equitas Bank. I’m here to assist you with your banking needs and make your experience smooth and convenient. How can I help you today?"

def is_greeting_query(text: str) -> bool:
    """Check if the query is a greeting"""
    if not text:
        return False
    
    text_lower = text.lower().strip()
    greeting_patterns = [
        r'^(hello|hi|hey|greetings|good morning|good afternoon|good evening|namaste|namaskar)',
        r'^(hello|hi|hey)\s*$',
        r'^start$',
        r'^begin$',
        r'^greeting$'
    ]
    
    for pattern in greeting_patterns:
        if re.search(pattern, text_lower):
            return True
    
    return False

@app.get("/greeting")
async def get_greeting():
    """Get initial greeting message from the bot"""
    greeting = get_greeting_message()
    return {
        "success": True,
        "greeting": greeting,
        "message": "Greeting generated successfully"
    }

@app.post("/chat")
async def chat(request: ConversationRequest):
    global conversation_history
    
    print(f"\n{'='*80}")
    print(f"💬 CHAT REQUEST RECEIVED")
    print(f"{'='*80}")
    print(f"   - User query: \"{request.user_input}\"")
    print(f"   - Current conversation history length: {len(conversation_history)} messages")
    
    # Hard debounce duplicate /chat sends
    if _is_duplicate_user_query(request.user_input):
        print("🛑 Debounced duplicate /chat message")
        return {
            "success": False,
            "response": "",
            "message": "Duplicate message ignored",
            "conversation_history": conversation_history
        }
    
    # Validate query - reject noise-only inputs
    if is_noise_only_query(request.user_input):
        print(f"   🚫 REJECTED: Query is noise/STT artifact, not a real user query")
        print(f"   💡 Skipping processing to prevent unwanted responses")
        print(f"{'='*80}\n")
        
        # Don't add to conversation history
        return {
            "success": False,
            "response": "",
            "message": "Background noise detected. Please speak your query clearly.",
            "conversation_history": conversation_history
        }
    
    # Check if it's a PURE greeting query (only greeting, no other queries, and conversation is empty)
    # Don't treat as greeting if it also contains location/faq/product queries
    is_pure_greeting = (
        is_greeting_query(request.user_input) and 
        len(conversation_history) == 0 and
        not is_location_query(request.user_input) and
        not is_faq_query(request.user_input) and
        not is_product_query(request.user_input) and
        len(request.user_input.lower().strip().split()) <= 5  # Short queries only
    )
    
    if is_pure_greeting:
        print(f"   👋 Detected pure greeting query - sending welcome message")
        greeting = get_greeting_message()
        conversation_history.append(Message(role="user", content=request.user_input))
        conversation_history.append(Message(role="assistant", content=greeting))
        
        print(f"✅ Greeting sent successfully")
        print(f"{'='*80}\n")
        
        return {
            "success": True,
            "response": greeting,
            "conversation_history": conversation_history
        }
    
    # Add user message to history
    conversation_history.append(Message(role="user", content=request.user_input))
    
    # Get AI response (this will trigger RAG context retrieval)
    print(f"   - Calling get_watsonx_response() to process query with RAG...")
    ai_response = get_watsonx_response(conversation_history[:-1], request.user_input)
    
    if ai_response and not ai_response.startswith("Error"):
        # Add AI response to history
        conversation_history.append(Message(role="assistant", content=ai_response))
        
        print(f"✅ Chat request processed successfully")
        print(f"   - Response length: {len(ai_response)} characters")
        print(f"{'='*80}\n")
        
        return {
            "success": True,
            "response": ai_response,
            "conversation_history": conversation_history
        }
    else:
        print(f"❌ Chat request failed: {ai_response}")
        print(f"{'='*80}\n")
        raise HTTPException(status_code=500, detail=f"AI Error: {ai_response}")

@app.get("/conversation")
async def get_conversation():
    return {"conversation_history": conversation_history}

@app.post("/clear-conversation")
async def clear_conversation():
    global conversation_history
    try:
        print(f"🧹 Clearing conversation. Current history length: {len(conversation_history)}")
        conversation_history = []
        print("✅ Conversation cleared successfully!")
        return {"success": True, "message": "Conversation cleared!"}
    except Exception as e:
        print(f"❌ Error clearing conversation: {e}")
        raise HTTPException(status_code=500, detail=f"Error clearing conversation: {str(e)}")

@app.post("/generate-summary")
async def generate_summary():
    summary = get_conversation_summary(conversation_history)
    return {"summary": summary}

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        print(f"\n{'='*80}")
        print(f"📄 PROCESSING PDF UPLOAD: {file.filename}")
        print(f"{'='*80}")
        
        # Extract and clean text from PDF
        text_content = extract_text_from_pdf(file)
        
        if not text_content or len(text_content.strip()) < 100:
            print("⚠️ WARNING: PDF contains very little text. May not be properly readable.")
        
        # Process text into chunks
        print(f"🔄 Processing text into chunks...")
        chunks = process_pdf_text(text_content, file.filename)
        
        print(f"✅ PDF processing complete!")
        print(f"   - Filename: {file.filename}")
        print(f"   - Text length: {len(text_content)} characters")
        print(f"   - Chunks created: {len(chunks)}")
        print(f"   - Average chunk size: {len(text_content) // len(chunks) if chunks else 0} characters")
        print(f"{'='*80}\n")
        
        return PDFUploadResponse(
            success=True,
            message=f"PDF '{file.filename}' processed successfully. {len(chunks)} chunks generated and stored in knowledge base.",
            filename=file.filename,
            chunks_processed=len(chunks)
        )
    except HTTPException as e:
        print(f"❌ HTTP Exception: {e.detail}")
        raise e
    except Exception as e:
        print(f"❌ Error uploading PDF: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error uploading PDF: {str(e)}")

@app.post("/retrieve-context")
async def retrieve_context(query: str = "What was the main topic of the conversation?"):
    context = retrieve_relevant_context(query)
    return {"query": query, "context": context}

@app.get("/pdf-documents")
async def get_pdf_documents():
    """Get information about uploaded PDF documents"""
    try:
        if not pdf_collection:
            return {"documents": [], "total_chunks": 0}
        
        # Get all documents from collection
        results = pdf_collection.get()
        
        if not results['documents']:
            return {"documents": [], "total_chunks": 0}
        
        # Group by filename
        documents_info = {}
        for i, doc in enumerate(results['documents']):
            filename = results['metadatas'][i]['filename']
            if filename not in documents_info:
                documents_info[filename] = {
                    "filename": filename,
                    "chunks": 0,
                    "uploaded_at": results['metadatas'][i].get('uploaded_at', 'Unknown')
                }
            documents_info[filename]['chunks'] += 1
        
        return {
            "documents": list(documents_info.values()),
            "total_chunks": len(results['documents'])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving PDF documents: {str(e)}")

@app.delete("/pdf-documents/{filename}")
async def delete_pdf_document(filename: str):
    """Delete a PDF document and all its chunks from the knowledge base"""
    try:
        if not pdf_collection:
            raise HTTPException(status_code=404, detail="No PDF collection found")
        
        # Get all documents to find chunks for this filename
        results = pdf_collection.get()
        
        if not results['documents']:
            raise HTTPException(status_code=404, detail="No documents found")
        
        # Find all IDs for chunks of this filename
        ids_to_delete = []
        for i, metadata in enumerate(results['metadatas']):
            if metadata['filename'] == filename:
                ids_to_delete.append(results['ids'][i])
        
        if not ids_to_delete:
            raise HTTPException(status_code=404, detail=f"Document '{filename}' not found")
        
        # Delete the chunks
        pdf_collection.delete(ids=ids_to_delete)
        
        return {
            "success": True,
            "message": f"Document '{filename}' and {len(ids_to_delete)} chunks deleted successfully",
            "deleted_chunks": len(ids_to_delete)
        }
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting PDF document: {str(e)}")



# Add these imports at the top of main.py
from datetime import datetime, timedelta
import hashlib

# CRITICAL FIX 1: Improved duplicate detection with stricter thresholds
last_transcriptions = {}
DUPLICATE_THRESHOLD_SECONDS = 3  # Reduced from 5 to 3 seconds
MAX_SIMILARITY_RATIO = 0.75  # Reduced from 0.85 to 0.75 for stricter matching

def calculate_text_similarity(text1: str, text2: str) -> float:
    """Calculate similarity ratio between two texts"""
    if not text1 or not text2:
        return 0.0
    
    text1 = text1.lower().strip()
    text2 = text2.lower().strip()
    
    # Exact match
    if text1 == text2:
        return 1.0
    
    # Word-based comparison
    words1 = set(text1.split())
    words2 = set(text2.split())
    
    if not words1 or not words2:
        return 0.0
    
    # Jaccard similarity
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union) if union else 0.0

def is_duplicate_transcription(text: str) -> bool:
    """Check if transcription is duplicate"""
    global last_transcriptions
    
    if not text or len(text.strip()) == 0:
        return False
    
    text = text.strip()
    current_time = datetime.now()
    
    # Clean up old entries
    expired_keys = []
    for key, (stored_text, timestamp) in last_transcriptions.items():
        if (current_time - timestamp).total_seconds() > DUPLICATE_THRESHOLD_SECONDS:
            expired_keys.append(key)
    
    for key in expired_keys:
        del last_transcriptions[key]
    
    # Check for duplicates
    for stored_text, timestamp in last_transcriptions.values():
        time_diff = (current_time - timestamp).total_seconds()
        
        if time_diff <= DUPLICATE_THRESHOLD_SECONDS:
            similarity = calculate_text_similarity(text, stored_text)
            
            if similarity >= MAX_SIMILARITY_RATIO:
                print(f"   🚫 DUPLICATE DETECTED!")
                print(f"      - Similarity: {similarity:.2%}")
                print(f"      - Time diff: {time_diff:.1f}s")
                return True
    
    # Store new transcription
    text_hash = hashlib.md5(text.encode()).hexdigest()
    last_transcriptions[text_hash] = (text, current_time)
    
    return False

# CRITICAL FIX 2: Language detection with explicit English preference
def detect_text_language(text: str) -> str:
    """Detect language/script with preference for English"""
    if not text or len(text.strip()) == 0:
        return 'unknown'
    
    # Count characters by script
    eng_count = 0
    hin_count = 0
    tam_count = 0
    mal_count = 0
    
    for char in text:
        code_point = ord(char)
        
        # English/Latin
        if (0x0041 <= code_point <= 0x005A) or (0x0061 <= code_point <= 0x007A):
            eng_count += 1
        # Devanagari (Hindi)
        elif 0x0900 <= code_point <= 0x097F:
            hin_count += 1
        # Tamil
        elif 0x0B80 <= code_point <= 0x0BFF:
            tam_count += 1
        # Malayalam
        elif 0x0D00 <= code_point <= 0x0D7F:
            mal_count += 1
    
    # CRITICAL: Check for mixed languages first (code-switching)
    scripts_present = sum([
        eng_count > 0,
        hin_count > 0,
        tam_count > 0,
        mal_count > 0
    ])
    
    # If multiple scripts present, return the dominant one (for mixed language support)
    if scripts_present >= 2:
        # Mixed language - return the script with most characters
        script_counts = {
            'eng': eng_count,
            'hin': hin_count,
            'tam': tam_count,
            'mal': mal_count
        }
        max_script = max(script_counts, key=script_counts.get)
        if script_counts[max_script] > 0:
            return max_script
    
    # Single language detection
    # If ANY English letters detected, prefer English (STRICT)
    # This prevents English from being misdetected as Tamil/Hindi
    if eng_count > 0:
        # Check if English is significant (at least 30% of alphabetic chars OR at least 3 English chars)
        total_alphabetic = eng_count + hin_count + tam_count + mal_count
        if total_alphabetic > 0:
            # If English has at least 3 characters OR is 30%+ of text, it's English
            if eng_count >= 3 or eng_count >= total_alphabetic * 0.3:
                return 'eng'
            # If text is mostly English (no other scripts or very few), it's English
            if hin_count == 0 and tam_count == 0 and mal_count == 0:
                return 'eng'
    
    # If no English or very few, check other scripts
    script_counts = {
        'hin': hin_count,
        'tam': tam_count,
        'mal': mal_count
    }
    
    max_script = max(script_counts, key=script_counts.get)
    if script_counts[max_script] >= 2:
        return max_script
    
    # Default to English if uncertain
    return 'eng'

# --- STT session state ---
LANGUAGE_LOCK = None  # 'eng' | 'hin' | 'tam' | 'mal' | None
LAST_GOOD_STT_AT = None

def _is_mixed_language_text(text: str) -> bool:
    """
    Check if text contains multiple language scripts (code-switching).
    Returns True if text contains characters from 2+ different scripts.
    """
    if not text or len(text.strip()) == 0:
        return False
    
    eng_count = 0
    hin_count = 0
    tam_count = 0
    mal_count = 0
    
    for char in text:
        code_point = ord(char)
        
        # English/Latin
        if (0x0041 <= code_point <= 0x005A) or (0x0061 <= code_point <= 0x007A):
            eng_count += 1
        # Devanagari (Hindi)
        elif 0x0900 <= code_point <= 0x097F:
            hin_count += 1
        # Tamil
        elif 0x0B80 <= code_point <= 0x0BFF:
            tam_count += 1
        # Malayalam
        elif 0x0D00 <= code_point <= 0x0D7F:
            mal_count += 1
    
    # Count how many different scripts are present
    scripts_present = sum([
        eng_count > 0,
        hin_count > 0,
        tam_count > 0,
        mal_count > 0
    ])
    
    # If 2 or more scripts are present, it's mixed language
    return scripts_present >= 2


@app.post("/speech-to-text")
async def speech_to_text(
    file: UploadFile = File(...),
    language_preference: str = "auto"  # "eng" | "hin" | "tam" | "mal" | "auto"
) -> STTResponse:
    """
    Multilingual Speech-to-Text endpoint using Groq Whisper supporting Tamil, Hindi, Malayalam, and English.
    
    CRITICAL MULTILINGUAL FEATURES:
    - Handles code-switching: Users may switch languages within a single sentence
    - Preserves original scripts - no translation or merging between languages
    - Detects language automatically for each audio segment
    - Maintains correct spelling and script for each language
    - Outputs pure transcription only - preserves original language
    
    Examples:
    - "Hello, நான் வருகிறேன்" (English + Tamil) - ACCEPTED
    - "What is the interest rate? ब्याज दर क्या है?" (English + Hindi) - ACCEPTED
    - "Account details please, അക്കൗണ്ട് വിശദാംശങ്ങൾ" (English + Malayalam) - ACCEPTED
    """
    global groq_client, LANGUAGE_LOCK, LAST_GOOD_STT_AT

    print("\n" + "="*80)
    print("🎙️ GROQ WHISPER STT REQUEST (MULTILINGUAL MODE)")
    print("="*80)

    if not groq_client:
        raise HTTPException(status_code=503, detail="Groq Whisper STT not initialized")

    audio = await file.read()
    if len(audio) < 100:
        return STTResponse(success=False, transcription=None, text="", message="Audio too small")

    # Determine language mode
    user_pref = language_preference.lower() if language_preference else "auto"
    
    if user_pref == "auto":
        effective_lang = "auto"
        print(f"🌐 MULTILINGUAL MODE: language_preference=auto → using auto-detect")
    else:
        effective_lang = LANGUAGE_LOCK or user_pref
        if effective_lang in ("en", "english"):
            effective_lang = "eng"
        print(f"🌐 language_preference={language_preference}  🔒 LANGUAGE_LOCK={LANGUAGE_LOCK}  ➜ effective={effective_lang}")

    text = ""
    detected = "unknown"

    try:
        # Save audio to temporary file for Groq Whisper
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as temp_audio:
            temp_audio.write(audio)
            temp_audio_path = temp_audio.name
        
        print(f"   📁 Saved audio to temporary file: {temp_audio_path}")
        print(f"   📊 Audio size: {len(audio)} bytes")
        
        # Call Groq Whisper API
        print(f"   🎯 Calling Groq Whisper API...")
        
        with open(temp_audio_path, "rb") as audio_file:
            transcription = groq_client.audio.transcriptions.create(
                file=(file.filename or "audio.webm", audio_file.read()),
                model="whisper-large-v3-turbo",
                temperature=0,
                response_format="verbose_json",
            )
        
        # Clean up temporary file
        os.unlink(temp_audio_path)
        print(f"   🗑️ Cleaned up temporary file")
        
        # Extract transcription text
        text = transcription.text.strip() if hasattr(transcription, 'text') else ""
        detected_lang = transcription.language if hasattr(transcription, 'language') else "unknown"
        
        # Normalize detected language code
        if detected_lang in ("en", "english"):
            detected = "eng"
        elif detected_lang in ("ta", "tamil"):
            detected = "tam"
        elif detected_lang in ("hi", "hindi"):
            detected = "hin"
        elif detected_lang in ("ml", "malayalam"):
            detected = "mal"
        else:
            detected = detected_lang
        
        # Validate detected language against actual text script
        if text and detected in ["eng", "tam", "hin", "mal"]:
            actual_lang = detect_text_language(text)
            
            # If detected language doesn't match actual text script, correct it
            if actual_lang != "unknown" and actual_lang != detected:
                print(f"⚠️ Language mismatch: Whisper said '{detected}' but text script is '{actual_lang}'")
                print(f"   🔄 Correcting: '{detected}' -> '{actual_lang}'")
                detected = actual_lang
            
            print(f"✅ Whisper STT: detected={detected} (validated)  sample='{text[:80]}'")
        
        if not text:
            print(f"   ⚠️ WARNING: Whisper returned empty text")
    
    except Exception as e:
        print(f"❌ Groq Whisper API error: {str(e)}")
        import traceback
        traceback.print_exc()
        text = ""
        detected = "unknown"

    # Step 3: Enhanced duplicate prevention (both audio content and text)
    # Check for duplicate audio content first
    audio_hash = hashlib.md5(audio).hexdigest()
    current_time = datetime.now()
    
    # Check if we've processed this exact audio recently (within 10 seconds)
    global last_audio_hashes
    if not hasattr(speech_to_text, 'last_audio_hashes'):
        speech_to_text.last_audio_hashes = {}
    
    # Clean up old audio hashes
    expired_hashes = []
    for hash_key, timestamp in speech_to_text.last_audio_hashes.items():
        if (current_time - timestamp).total_seconds() > 10:  # 10 second window
            expired_hashes.append(hash_key)
    
    for hash_key in expired_hashes:
        del speech_to_text.last_audio_hashes[hash_key]
    
    # Check if this audio was already processed
    if audio_hash in speech_to_text.last_audio_hashes:
        time_diff = (current_time - speech_to_text.last_audio_hashes[audio_hash]).total_seconds()
        print(f"🚫 Duplicate audio detected! Same audio processed {time_diff:.1f}s ago")
        return STTResponse(success=False, transcription=None, text="", message="Duplicate audio detected")
    
    # Store audio hash
    speech_to_text.last_audio_hashes[audio_hash] = current_time
    
    # Check for duplicate text transcription
    if text and is_duplicate_transcription(text):
        return STTResponse(success=False, transcription=None, text="", message="Duplicate transcription detected")

    # Step 4: Noise filtering
    text = (text or "").strip()
    if is_noise_only_query(text):
        text = ""

    # Step 5: Validate detected language against actual text content
    # CRITICAL: For multilingual support, be flexible with language detection
    if text and detected in ["eng", "tam", "hin", "mal"]:
        # Check if text contains mixed languages (code-switching)
        actual_lang = detect_text_language(text)
        is_mixed_language = _is_mixed_language_text(text)
        
        if is_mixed_language:
            print(f"🌐 MULTILINGUAL TEXT DETECTED: Text contains multiple scripts (code-switching)")
            print(f"   Detected: {detected}, Actual scripts present: {actual_lang}")
            print(f"   ✅ ACCEPTING mixed language text - preserving all scripts as spoken")
            # For mixed language, accept the text as-is (preserve all scripts)
            # Don't change detected language - keep it as detected by STT
            # This preserves code-switching (e.g., "Hello, நான் வருகிறேன்")
        else:
            # Single language - validate detection
            if actual_lang != "unknown" and actual_lang != detected:
                print(f"⚠️ Language mismatch detected: STT said '{detected}' but text is '{actual_lang}'")
                print(f"   🔄 Correcting detected language from '{detected}' to '{actual_lang}'")
                detected = actual_lang
        
        # CRITICAL: Only update LANGUAGE_LOCK if user is NOT in auto mode
        # In auto mode, don't lock language to allow free language switching
        if user_pref != "auto" and detected in ["eng", "tam", "hin", "mal"]:
            LANGUAGE_LOCK = detected
            LAST_GOOD_STT_AT = datetime.now()
            print(f"🔒 LANGUAGE_LOCK set to '{detected}' (user selected specific language)")
        elif user_pref == "auto":
            # In auto mode, don't lock - allow language switching
            print(f"🌐 Auto mode: Not locking language (allows multilingual switching)")
        else:
            print(f"⚠️ Cannot set LANGUAGE_LOCK: detected language '{detected}' is invalid")

    # -------------------------------
    # Step 6: STRICT NOISE + LANGUAGE FILTERING
    # -------------------------------
    filtered_text = text
    if filtered_text:
        # --- Noise marker filtering ---
        noise_markers = [
            "(music)", "(Music)", "(MUSIC)",
            "(crosstalk)", "(Crosstalk)", "(CROSSTALK)",
            "(traffic noise)", "(Traffic noise)", "(Traffic Noise)", "(TRAFFIC NOISE)",
            "(background noise)", "(Background noise)", "(Background Noise)", "(BACKGROUND NOISE)",
            "(mechanical", "(Mechanical", "(MECHANICAL)",
            "(rushing water)", "(Rushing water)", "(Rushing Water)", "(RUSHING WATER)",
            "(wind)", "(Wind)", "(WIND)",
            "(wind blowing)", "(Wind blowing)", "(Wind Blowing)", "(WIND BLOWING)",
            "(blowing wind)", "(Blowing wind)", "(Blowing Wind)", "(BLOWING WIND)",
            "(whooshing sound)", "(Whooshing sound)", "(Whooshing Sound)", "(WHOOSHING SOUND)",
            "(people chattering)", "(People chattering)", "(People Chattering)", "(PEOPLE CHATTERING)",
            "(people laughing)", "(People laughing)", "(People Laughing)", "(PEOPLE LAUGHING)",
            "(train whirring)", "(Train whirring)", "(Train Whirring)", "(TRAIN WHIRRING)",
            "(people talking in the background)", "(People talking in the background)",
            "(People Talking In The Background)", "(PEOPLE TALKING IN THE BACKGROUND)",
            "(background chatter)", "(Background chatter)", "(Background Chatter)", "(BACKGROUND CHATTER)",
            "(background)", "(Background)", "(BACKGROUND)",
            "(chatter)", "(Chatter)", "(CHATTER)",
            "(talking)", "(Talking)", "(TALKING)",
            "(noise)", "(Noise)", "(NOISE)",
            # CRITICAL: Add new noise patterns
            "(static hissing)", "(Static hissing)", "(Static Hissing)", "(STATIC HISSING)",
            "(static)", "(Static)", "(STATIC)",
            "(hissing)", "(Hissing)", "(HISSING)",
            "(computer beeping)", "(Computer beeping)", "(Computer Beeping)", "(COMPUTER BEEPING)",
            "(beeping)", "(Beeping)", "(BEEPING)",
            "(computer)", "(Computer)", "(COMPUTER)",
            "(electronic", "(Electronic", "(ELECTRONIC)",
            "(buzzing)", "(Buzzing)", "(BUZZING)",
            "(humming)", "(Humming)", "(HUMMING)",
            "(whirring)", "(Whirring)", "(WHIRRING)"
        ]
        if any(marker.lower() in filtered_text.lower() for marker in noise_markers):
            print("🚫 Filtered out: noise marker detected")
            filtered_text = ""

        # --- CRITICAL: Validate detected language matches text script ---
        # For multilingual support, be more flexible - accept mixed language text
        is_mixed = _is_mixed_language_text(filtered_text)
        
        if is_mixed:
            # Mixed language text is valid - accept it (code-switching)
            print(f"🌐 Accepting mixed language text (code-switching detected)")
            print(f"   ✅ Preserving all scripts as spoken - no translation or merging")
        elif detected in ["tam", "hin", "mal"]:
            actual_lang = detect_text_language(filtered_text)
            # Only reject if text is clearly English but detected as non-English (and not mixed)
            if actual_lang == "eng" and detected != "eng":
                print(f"🚫 Rejecting transcription: Detected as '{detected}' but text is clearly English")
                print(f"   Text sample: '{filtered_text[:100]}'")
                filtered_text = ""
            elif actual_lang != "unknown" and actual_lang != detected:
                print(f"⚠️ Language mismatch: Detected '{detected}' but text script is '{actual_lang}'")
                # Don't reject, but log the mismatch
        
        # --- Strict language allowlist (English/Hindi/Tamil/Malayalam) ---
        allowed_chars_pattern = re.compile(
            r"^[0-9A-Za-z\s\.,!\?\-:;'\"()\/\u0900-\u097F\u0B80-\u0BFF\u0D00-\u0D7F]+$"
        )
        disallowed_scripts = [
            r"[\u0400-\u04FF]", r"[\u0600-\u06FF]", r"[\u0750-\u077F]",
            r"[\u08A0-\u08FF]", r"[\u0980-\u09FF]", r"[\u0A00-\u0A7F]",
            r"[\u0A80-\u0AFF]", r"[\u0B00-\u0B7F]",  # Oriya
            r"[\u0C00-\u0C7F]", r"[\u0C80-\u0CFF]", r"[\u0D80-\u0DFF]",
            r"[\u0E00-\u0E7F]", r"[\u0E80-\u0EFF]", r"[\u0F00-\u0FFF]",
            r"[\u1000-\u109F]", r"[\u1780-\u17FF]", r"[\u4E00-\u9FFF]",
            r"[\u3040-\u309F]", r"[\u30A0-\u30FF]", r"[\uAC00-\uD7AF]",
            r"[\u0590-\u05FF]", r"[\u0370-\u03FF]", r"[\u1E00-\u1EFF]", r"[\u0100-\u017F]",
        ]
        if any(re.search(p, filtered_text) for p in disallowed_scripts):
            print("🚫 Rejecting transcription: unsupported script detected")
            filtered_text = ""
        elif not allowed_chars_pattern.match(filtered_text):
            print("🚫 Rejecting transcription: invalid characters outside supported scripts")
            filtered_text = ""

    # --- Final message ---
    if not filtered_text:
        message = "No valid speech detected (noise or unsupported language filtered)."
    else:
        lang_name = {"eng": "English", "tam": "Tamil", "hin": "Hindi", "mal": "Malayalam"}.get(detected, detected)
        message = f"Transcription successful (detected: {lang_name}), filtered to English/Hindi/Tamil/Malayalam only."

    print(f"🧩 Final STT output: '{filtered_text}'\n📢 {message}")

    return STTResponse(
        success=bool(filtered_text),
        transcription=None,
        text=filtered_text,
        message=message
    )


LAST_USER_MSG = None
LAST_USER_MSG_AT = datetime.min
CHAT_DEBOUNCE_SECONDS = 2.0

def _is_duplicate_user_query(msg: str) -> bool:
    global LAST_USER_MSG, LAST_USER_MSG_AT
    if not msg: return False
    now = datetime.now()
    if LAST_USER_MSG:
        # Same text within the debounce window?
        if calculate_text_similarity(LAST_USER_MSG, msg) >= 0.9 and \
           (now - LAST_USER_MSG_AT).total_seconds() <= CHAT_DEBOUNCE_SECONDS:
            return True
    LAST_USER_MSG = msg
    LAST_USER_MSG_AT = now
    return False

@app.post("/text-to-speech")
async def text_to_speech(request: TTSRequest):
    """Convert text to speech using ElevenLabs TTS"""
    global elevenlabs_tts_client
    
    print("\n" + "="*80)
    print("🔊 ELEVENLABS TTS REQUEST")
    print("="*80)
    print(f"   - Text: {request.text[:100]}..." if len(request.text) > 100 else f"   - Text: {request.text}")
    
    if not elevenlabs_tts_client:
        raise HTTPException(status_code=503, detail="ElevenLabs TTS not initialized")
    
    if not request.text or len(request.text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        # Generate audio using ElevenLabs TTS
        audio = elevenlabs_tts_client.text_to_speech.convert(
            text=request.text,
            voice_id="FGY2WhTYpPnrIDTdsKH5",
            model_id="eleven_multilingual_v2",
            output_format="mp3_44100_128",
        )
        
        # Convert audio generator to bytes
        audio_bytes = b"".join(audio)
        
        print(f"✅ TTS audio generated successfully ({len(audio_bytes)} bytes)")
        print("="*80 + "\n")
        
        # Return audio as streaming response
        return StreamingResponse(
            BytesIO(audio_bytes),
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": "attachment; filename=speech.mp3",
                "Content-Length": str(len(audio_bytes))
            }
        )
    except Exception as e:
        print(f"❌ Error generating TTS audio: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error generating TTS audio: {str(e)}")

"""
MULTILINGUAL SPEECH RECOGNITION INSTRUCTIONS (GROQ WHISPER):
============================================

You are using Groq's Whisper STT - a multilingual speech recognition system that handles:
- Tamil (தமிழ்) - Tamil script
- Hindi (हिन्दी) - Devanagari script  
- Malayalam (മലയാളം) - Malayalam script
- English - Latin script

CRITICAL REQUIREMENTS:
1. Detect language automatically for each audio segment
2. Handle code-switching: Users may switch languages within a single sentence
3. Transcribe each segment in its original language/script (no translation)
4. Maintain correct spelling and script for each language
5. Use contextual clues from previous sentences when uncertain
6. Do NOT merge or auto-correct between languages
7. Output pure transcription only - preserve original language

EXAMPLES OF CODE-SWITCHING:
- "Hello, நான் வருகிறேன்" (English + Tamil)
- "What is the interest rate? ब्याज दर क्या है?" (English + Hindi)
- "Account details please, അക്കൗണ്ട് വിശദാംശങ്ങൾ" (English + Malayalam)

The system uses Groq Whisper (whisper-large-v3-turbo) to automatically detect and handle these mixed-language scenarios.
"""

@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "timestamp": datetime.now().isoformat(),
        "conversation_history_length": len(conversation_history),
        "authenticated": bearer_token is not None,
        "groq_whisper_stt_ready": groq_client is not None,
        "elevenlabs_tts_ready": elevenlabs_tts_client is not None
    }

if __name__ == "__main__":
    import uvicorn
    import signal
    import sys
    
    def signal_handler(sig, frame):
        print("\n\n🛑 Received shutdown signal (Ctrl+C)")
        print("🧹 Cleaning up...")
        sys.exit(0)
    
    # Register signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        uvicorn.run(
            app, 
            host="0.0.0.0", 
            port=8000,
            log_level="info",
            access_log=True
        )
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Server error: {e}")
    finally:
        print("👋 Server shutdown complete") 


        