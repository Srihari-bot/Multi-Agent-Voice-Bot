import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import SpeechRecognition, { useSpeechRecognition } from 'react-speech-recognition';
import { 
  FaMicrophone, 
  FaMicrophoneSlash, 
  FaTrash, 
  FaPlay,
  FaStop,
  FaRobot,
  FaUser,
  FaVolumeUp,
  FaVolumeMute
} from 'react-icons/fa';
import './App.css';

// API Configuration
const API_BASE_URL = 'http://localhost:8000';

function App() {
  const [conversationHistory, setConversationHistory] = useState([]);
  const [isListening, setIsListening] = useState(false);
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [continuousMode, setContinuousMode] = useState(false);
  
  const { transcript, listening, resetTranscript } = useSpeechRecognition();
  const conversationEndRef = useRef(null);
  
  // Speech synthesis using ElevenLabs TTS
  const [isSpeaking, setIsSpeaking] = useState(false);
  const currentAudioRef = useRef(null);
  
  // Speech detection state
  const [isProcessingSpeech, setIsProcessingSpeech] = useState(false);
  const [speechTimeout, setSpeechTimeout] = useState(null);
  const [lastTranscript, setLastTranscript] = useState('');
  
  // Audio feedback prevention
  const [isBotSpeaking, setIsBotSpeaking] = useState(false);
  const [microphoneMuted, setMicrophoneMuted] = useState(false);
  const [audioContext, setAudioContext] = useState(null);
  const [analyser, setAnalyser] = useState(null);
  const [voiceActivityThreshold, setVoiceActivityThreshold] = useState(20);
  
  // Interruption handling
  const [currentRequest, setCurrentRequest] = useState(null);
  const abortControllerRef = useRef(null);
  
  // Language support
  const [currentLanguage, setCurrentLanguage] = useState('auto');
  const [speechRecognitionSupported, setSpeechRecognitionSupported] = useState(false);
  
  // Groq Whisper STT support (replacing ElevenLabs STT)
  const [useElevenLabsSTT, setUseElevenLabsSTT] = useState(true);
  
  // Conversation flow control
  const [conversationFlowActive, setConversationFlowActive] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [mediaRecorder, setMediaRecorder] = useState(null);
  const [audioChunks, setAudioChunks] = useState([]);
  const mediaRecorderRef = useRef(null);
  const audioStreamRef = useRef(null); // Store stream separately to stop tracks
  const audioChunksRef = useRef([]);
  const lastSentTextRef = useRef("");
  const lastSentAtRef = useRef(0);
  const greetingSpokenRef = useRef(false);  // Track if greeting has been spoken

  // Auto-scroll to bottom of conversation
  useEffect(() => {
    conversationEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [conversationHistory]);

  // Auto-start next recording cycle when processing is complete
  useEffect(() => {
    console.log('🔄 useEffect triggered - checking conditions:');
    console.log(`   continuousMode: ${continuousMode}`);
    console.log(`   conversationFlowActive: ${conversationFlowActive}`);
    console.log(`   isProcessingSpeech: ${isProcessingSpeech}`);
    console.log(`   isLoading: ${isLoading}`);
    console.log(`   isRecording: ${isRecording}`);
    console.log(`   isSpeaking: ${isSpeaking}`);
    console.log(`   microphoneMuted: ${microphoneMuted}`);
    console.log(`   isBotSpeaking: ${isBotSpeaking}`);
    
    // Only auto-start if we're in continuous mode and all conditions are met
    // CRITICAL: Ensure microphone is not muted and bot is not speaking
    if (continuousMode && conversationFlowActive && !isProcessingSpeech && !isLoading && !isRecording && !isSpeaking && !microphoneMuted && !isBotSpeaking && isListening) {
      console.log('🔄 All conditions met - auto-starting next recording cycle...');
      const timeout = setTimeout(() => {
        console.log('🔄 Timeout triggered - checking conditions again...');
        console.log(`   continuousMode: ${continuousMode}`);
        console.log(`   conversationFlowActive: ${conversationFlowActive}`);
        console.log(`   isProcessingSpeech: ${isProcessingSpeech}`);
        console.log(`   isLoading: ${isLoading}`);
        console.log(`   isRecording: ${isRecording}`);
        console.log(`   isSpeaking: ${isSpeaking}`);
        console.log(`   microphoneMuted: ${microphoneMuted}`);
        console.log(`   isBotSpeaking: ${isBotSpeaking}`);
        
        // Double-check all conditions before starting
        if (continuousMode && conversationFlowActive && !isProcessingSpeech && !isLoading && !isRecording && !isSpeaking && !microphoneMuted && !isBotSpeaking && isListening) {
          console.log('🔄 Starting next recording chunk automatically...');
          if (useElevenLabsSTT) {
            startElevenLabsRecordingChunk();
          } else {
            startListening();
          }
        } else {
          console.log('⚠️ Conditions changed during timeout - not starting next recording');
        }
      }, 2000); // CRITICAL: Increased to 2 seconds to ensure TTS is completely finished and no echo
      
      return () => {
        console.log('🔄 useEffect cleanup - clearing timeout');
        clearTimeout(timeout);
      };
    } else {
      console.log('⚠️ Conditions not met - not starting next recording');
    }
  }, [continuousMode, conversationFlowActive, isProcessingSpeech, isLoading, isRecording, isSpeaking, microphoneMuted, isBotSpeaking, isListening]);

  // Initialize speech recognition support check
  useEffect(() => {
    // Check speech recognition support
    if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
      console.error('Speech recognition not supported in this browser');
      setError('Speech recognition is not supported in this browser. Please use Chrome, Edge, or Safari.');
      setSpeechRecognitionSupported(false);
    } else {
      setSpeechRecognitionSupported(true);
      console.log('✅ Speech recognition is supported in this browser');
    }
  }, []);

  // Check authentication status on component mount
  useEffect(() => {
    checkAuthStatus();
    testBackendConnection();
    loadInitialGreeting();
  }, []);

  const loadInitialGreeting = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/greeting`);
      if (response.data.success && response.data.greeting) {
        // Add greeting to conversation history if empty or if greeting is missing
        setConversationHistory(prev => {
          // Check if greeting already exists
          const hasGreeting = prev.some(msg => 
            msg.role === 'assistant' && 
            msg.content && 
            msg.content.includes('Welcome to Equitas Bank')
          );
          
          // Only add if conversation is empty or greeting is missing
          if (prev.length === 0 || !hasGreeting) {
            // If conversation has messages but no greeting, add greeting at the start
            if (prev.length > 0 && !hasGreeting) {
              return [
                {
                  role: "assistant",
                  content: response.data.greeting
                },
                ...prev
              ];
            }
            // If conversation is empty, just add greeting
            return [
              {
                role: "assistant",
                content: response.data.greeting
              }
            ];
          }
          return prev;
        });
        
          // Speak the greeting message with TTS (only once)
          if (!greetingSpokenRef.current) {
            console.log('✅ Initial greeting loaded - preparing to speak with TTS');
          
          // Double-check flag to prevent duplicate speaking
          if (greetingSpokenRef.current) {
            console.log('🔇 Greeting already spoken, skipping duplicate');
            return;
          }
          
          // Mark as spoken immediately to prevent duplicates
          greetingSpokenRef.current = true;
          
          // Speak greeting using ElevenLabs TTS
          setTimeout(async () => {
            try {
              await speakText(response.data.greeting);
              console.log('✅ TTS finished speaking greeting');
              console.log('🔄 Automatically starting STT listening after greeting...');
              // Automatically start conversation STT listening after greeting finishes
              setTimeout(() => {
                if (useElevenLabsSTT) {
                  startElevenLabsContinuousMode();
                } else {
                  startContinuousMode();
                }
              }, 500); // Small delay to ensure TTS is completely finished
            } catch (error) {
              console.error('❌ Error speaking greeting:', error);
              // Reset flag on error so it can retry
              greetingSpokenRef.current = false;
            }
          }, 300);
        } else {
          console.log('🔇 Greeting already spoken, skipping TTS');
        }
      }
    } catch (error) {
      console.error('Error loading greeting:', error);
      // Don't show error, just continue without greeting
    }
  };

  const testBackendConnection = async () => {
    try {
      console.log('🔍 Testing backend connection...');
      const response = await axios.get(`${API_BASE_URL}/health`);
      console.log('✅ Backend connection successful:', response.data);
    } catch (error) {
      console.error('❌ Backend connection failed:', error);
      setError('Cannot connect to backend server. Please ensure the backend is running on port 8000.');
    }
  };

  // Handle speech recognition with intelligent pause detection and interruption
  useEffect(() => {
    if (transcript && isListening) {
      const cleanTranscript = transcript.trim();
      
      console.log(`📝 Raw transcript: "${transcript}"`);
      console.log(`📝 Clean transcript: "${cleanTranscript}"`);
      console.log(`📝 Last transcript: "${lastTranscript}"`);
      
      // Only process if transcript is not empty and has changed
      if (cleanTranscript && cleanTranscript !== lastTranscript) {
        console.log(`📝 New speech detected: "${cleanTranscript}"`);
        setLastTranscript(cleanTranscript);
        
        // If bot is currently speaking, interrupt it immediately
        if (isSpeaking) {
          stopSpeaking();
        }
        
        // If there's an ongoing request, cancel it
        if (abortControllerRef.current) {
          abortControllerRef.current.abort();
        }
        
        // Clear any existing timeout
        if (speechTimeout) {
          clearTimeout(speechTimeout);
        }
        
        // Set a timeout to wait for more speech (2 seconds)
        const timeout = setTimeout(() => {
          if (cleanTranscript.length >= 3) {
            console.log('✅ Processing speech input:', cleanTranscript);
            setIsProcessingSpeech(true);
            handleVoiceInput(cleanTranscript);
            resetTranscript();
            setLastTranscript('');
            setIsProcessingSpeech(false);
          } else {
            console.log('⚠️ Transcript too short, waiting for more...');
          }
        }, 2000); // Wait 2 seconds after last speech input
        
        setSpeechTimeout(timeout);
      }
    }
  }, [transcript, isListening, isProcessingSpeech, lastTranscript, speechTimeout, isSpeaking]);

  const checkAuthStatus = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/status`);
      setIsAuthenticated(response.data.authenticated);
      if (response.data.conversation_history) {
        setConversationHistory(response.data.conversation_history);
      }
    } catch (error) {
      console.error('Error checking auth status:', error);
      setIsAuthenticated(false);
    }
  };

  const validateSpeechInput = (text) => {
    const cleanText = text.trim();
    
    // Basic validation - check length
    if (!cleanText || cleanText.length < 3) {
      return { isValid: false, error: 'Speech too short. Please try speaking again.' };
    }
    
    // Enhanced noise filtering - check for common noise patterns
    const noisePatterns = [
      /^(traffic|noise|background|ambient|microphone|squeal|squeak|music|wind|blowing)/i,
      /^(people talking|talking in background|crowd|train|bus)/i,
      /^(unable to assist|contact our support|support team)/i,
      /^\(.*noise.*\)/i,
      /^\(.*background.*\)/i,
      /^\(.*Background.*\)/i,
      /^\(.*BACKGROUND.*\)/i,
      /^\(.*music.*\)/i,
      /^\(.*Music.*\)/i,
      /^\(.*MUSIC.*\)/i,
      /^\(.*wind.*\)/i,
      /^\(.*Wind.*\)/i,
      /^\(.*WIND.*\)/i,
      /^\(.*wind.*blowing.*\)/i,
      /^\(.*blowing.*wind.*\)/i,
      /^\(.*traffic.*\)/i,
      /^\(.*crowd.*\)/i,
      /^\(.*people.*\)/i,
      /^\(.*train.*\)/i,
      /^\(.*bus.*\)/i,
      /^\(.*ambient.*\)/i,
      /^\(.*microphone.*\)/i,
      /^\(.*squeal.*\)/i,
      /^\(.*squeak.*\)/i,
      /^\(.*unable.*\)/i,
      /^\(.*support.*\)/i,
      /^\(.*contact.*\)/i,
      /^\(.*assist.*\)/i,
      /^\(.*query.*\)/i,
      /^\(.*request.*\)/i,
      /^\(.*personalized.*\)/i,
      /^\(.*assistance.*\)/i,
      /^\(.*team.*\)/i,
      // Wind blowing specific patterns
      /^\(wind.*blowing\)/i,
      /^\(blowing.*wind\)/i,
      /^wind.*blowing/i,
      /^blowing.*wind/i,
      // Double parentheses patterns (STT artifacts)
      /^\(\(.*\)\)/i,
      /^\(\(.*\)/i,
      /^\(.*\)\)/i,
      // Specific foreign language STT artifacts
      /.*balon.*pelancongan.*digerakkan.*/i,
      /^\(.*balon.*\)/i,
      /^\(.*pelancongan.*\)/i,
      /^\(.*digerakkan.*\)/i,
      /balon.*pelancongan/i,
      /balon.*digerakkan/i
    ];
    
    // Check if text matches any noise pattern
    const isNoise = noisePatterns.some(pattern => pattern.test(cleanText));
    
    if (isNoise) {
      return { isValid: false, error: 'Background noise detected. Please speak clearly.' };
    }
    
    // Check for repetitive patterns (like the user mentioned)
    const words = cleanText.toLowerCase().split(/\s+/);
    const wordCount = {};
    
    // Count word frequency
    words.forEach(word => {
      if (word.length > 2) { // Only count words longer than 2 characters
        wordCount[word] = (wordCount[word] || 0) + 1;
      }
    });
    
    // Check if any word appears too frequently (more than 30% of total words)
    const totalWords = words.filter(word => word.length > 2).length;
    const maxAllowedRepetitions = Math.max(1, Math.floor(totalWords * 0.3));
    
    const hasExcessiveRepetition = Object.values(wordCount).some(count => count > maxAllowedRepetitions);
    
    if (hasExcessiveRepetition) {
      return { isValid: false, error: 'Repetitive speech detected. Please speak more naturally.' };
    }
    
    // Check for very short meaningful content
    const meaningfulWords = words.filter(word => 
      word.length > 2 && 
      !/^(the|and|or|but|in|on|at|to|for|of|with|by|is|are|was|were|be|been|being|have|has|had|do|does|did|will|would|could|should|may|might|can|must|shall)/i.test(word)
    );
    
    if (meaningfulWords.length < 2) {
      return { isValid: false, error: 'Please speak more clearly with meaningful words.' };
    }
    
    return { isValid: true, text: cleanText };
  };

  const handleVoiceInput = async (text) => {
    // Validate the speech input
    const validation = validateSpeechInput(text);
    
    if (!validation.isValid) {
      setError(validation.error);
      return;
    }
    
    const cleanText = validation.text;
    
    // Dedupe early: block if similar to last sent within 6 seconds
    const nowTs = Date.now();
    const isSimilarText = lastSentTextRef.current && 
      nowTs - lastSentAtRef.current < 6000 &&
      (
        // Exact match
        lastSentTextRef.current === cleanText ||
        // Similar match (remove first word and compare)
        lastSentTextRef.current.split(' ').slice(1).join(' ') === cleanText.split(' ').slice(1).join(' ') ||
        // Very similar length and content (90% similarity)
        (Math.abs(lastSentTextRef.current.length - cleanText.length) < 10 && 
         lastSentTextRef.current.split(' ').length === cleanText.split(' ').length &&
         lastSentTextRef.current.split(' ').filter((word, i) => word === cleanText.split(' ')[i]).length / cleanText.split(' ').length > 0.9)
      );
      
    if (isSimilarText) {
      console.log('🚫 Similar voice input within window, skipping');
      console.log(`   Previous: "${lastSentTextRef.current}"`);
      console.log(`   Current:  "${cleanText}"`);
      return;
    }

    // Check if this is the same as the last message to prevent duplicates
    if (conversationHistory.length > 0 && 
        conversationHistory[conversationHistory.length - 1].content === cleanText) {
      return;
    }

    // Ensure greeting is present if conversation is empty
    // BUT don't reload if greeting was already spoken (to prevent duplicate TTS)
    if (conversationHistory.length === 0 && !greetingSpokenRef.current) {
      console.log('⚠️ Conversation empty, loading greeting first...');
      await loadInitialGreeting();
      // Wait a bit for greeting to be set
      await new Promise(resolve => setTimeout(resolve, 200));
    }

    setIsLoading(true);
    setError('');

    // Create a new AbortController for this request
    const abortController = new AbortController();
    abortControllerRef.current = abortController;
    setCurrentRequest(abortController);

    try {
      // Get current conversation history (should include greeting if it was empty)
      const currentHistory = conversationHistory.length === 0 
        ? [{ role: "assistant", content: "Hello! Welcome to Equitas Bank. I'm here to help you find nearby branches and ATMs. Currently, I can assist with location queries. In the future, I'll be able to help with all your banking needs. How can I assist you today?" }]
        : conversationHistory;
      
      const response = await axios.post(`${API_BASE_URL}/chat`, {
        messages: currentHistory,
        user_input: text
      }, {
        signal: abortController.signal
      });

      if (response.data.success) {
        // CRITICAL: Stop ALL STT recording IMMEDIATELY when response received
        // This prevents STT from recording while TTS is speaking
        console.log('🛑 CRITICAL: Stopping ALL STT recording immediately when response received...');
        if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
          console.log('🛑 Stopping active MediaRecorder immediately');
          try {
            mediaRecorderRef.current.stop();
          } catch (e) {
            console.log('⚠️ Error stopping recorder:', e);
          }
        }
        // Stop all audio tracks to prevent new recordings
        if (audioStreamRef.current) {
          audioStreamRef.current.getTracks().forEach(track => {
            track.stop();
            console.log('🔇 Stopped audio track to prevent recording during TTS');
          });
          audioStreamRef.current = null;
        }
        
        // Set states IMMEDIATELY to prevent new recording chunks
        setIsRecording(false);
        setIsProcessingSpeech(true);
        setIsSpeaking(true); // Mark as speaking to block new recordings
        setIsBotSpeaking(true);
        setMicrophoneMuted(true); // Mute immediately
        
        // Ensure greeting is preserved in conversation history
        let updatedHistory = response.data.conversation_history || [];
        
        // Check if greeting exists, if not and conversation should have it, add it
        const hasGreeting = updatedHistory.some(msg => 
          msg.role === 'assistant' && 
          msg.content && 
          msg.content.includes('Welcome to Equitas Bank')
        );
        
        // If no greeting and conversation is fresh, ensure greeting is first
        if (!hasGreeting && updatedHistory.length > 0) {
          const greetingMsg = {
            role: "assistant",
            content: "Hello! Welcome to Equitas Bank. I'm here to help you find nearby branches and ATMs. Currently, I can assist with location queries. In the future, I'll be able to help with all your banking needs. How can I assist you today?"
          };
          // Check if first message is from assistant (could be greeting)
          if (updatedHistory[0].role !== 'assistant') {
            updatedHistory = [greetingMsg, ...updatedHistory];
          }
        }
        
        setConversationHistory(updatedHistory);
        
        // CRITICAL: Start TTS IMMEDIATELY - don't await, fire and forget
        // This ensures TTS starts as soon as response is received
        speakText(response.data.response).catch(err => {
          console.error('❌ TTS error (non-blocking):', err);
        });
        
        // Phone-call mode: Let TTS onend event handle the restart
        // Removed competing restart mechanisms to prevent conflicts
        
        setSuccess('Message sent successfully!');
        setTimeout(() => setSuccess(''), 3000);
        // Mark last sent text/time for dedupe window
        lastSentTextRef.current = cleanText;
        lastSentAtRef.current = nowTs;
      }
    } catch (error) {
      // Don't show error if request was aborted (interrupted)
      if (error.name !== 'CanceledError' && error.code !== 'ERR_CANCELED') {
        setError(error.response?.data?.detail || 'Error processing voice input');
      }
    } finally {
      setIsLoading(false);
      setCurrentRequest(null);
      abortControllerRef.current = null;
      
      // Phone-call mode: Let useEffect handle the restart automatically
      // Removed backup restart mechanism to prevent conflicts
    }
  };

  const startListening = () => {
    // Check if speech recognition is supported
    if (!speechRecognitionSupported) {
      setError('Speech recognition is not supported in your browser. Please use Chrome, Edge, or Safari.');
      return;
    }

    setIsListening(true);
    // Reset transcript before starting
    resetTranscript();
    setLastTranscript('');
    
    // Configure speech recognition language based on user selection
    let speechRecognitionLang = 'en-US'; // Default to English for better compatibility
    
    if (currentLanguage === 'auto') {
      speechRecognitionLang = 'en-US'; // Use English recognition by default
      console.log(`🎤 Auto-detect mode: Using English recognition (best compatibility)`);
    } else if (currentLanguage === 'hin') {
      speechRecognitionLang = 'hi-IN'; // Hindi recognition
      console.log(`🎤 Hindi mode: Using Hindi recognition`);
    } else if (currentLanguage === 'tam') {
      speechRecognitionLang = 'ta-IN'; // Tamil recognition
      console.log(`🎤 Tamil mode: Using Tamil recognition`);
    } else if (currentLanguage === 'mal') {
      speechRecognitionLang = 'ml-IN'; // Malayalam recognition
      console.log(`🎤 Malayalam mode: Using Malayalam recognition`);
    } else if (currentLanguage === 'eng') {
      speechRecognitionLang = 'en-US'; // English recognition
      console.log(`🎤 English mode: Using English recognition`);
    } else {
      speechRecognitionLang = currentLanguage; // Use selected language as-is
      console.log(`🎤 Using language: ${currentLanguage}`);
    }
    
    console.log(`🎤 Starting speech recognition with language: ${speechRecognitionLang}`);
    
    // Start listening with proper configuration
    try {
      SpeechRecognition.startListening({ 
        continuous: true, 
        language: speechRecognitionLang,
        interimResults: true
      });
      console.log('✅ Speech recognition started! Please speak...');
      console.log('💡 Make sure to allow microphone permissions in your browser');
    } catch (error) {
      console.error('❌ Speech recognition error:', error);
      setError('Error starting speech recognition. Please allow microphone permissions and try again.');
      setTimeout(() => setError(''), 5000);
    }
  };

  const stopListening = () => {
    console.log('\n🛑 STOPPING VOICE CHAT');
    console.log('🛑'.repeat(30));
    
    // Stop ElevenLabs recording if active
    if (useElevenLabsSTT) {
      console.log('🛑 Stopping ElevenLabs continuous mode...');
      stopElevenLabsContinuousMode();
      return;
    }

    // Stop browser speech recognition
    console.log('🛑 Stopping browser speech recognition...');
    setIsListening(false);
    setContinuousMode(false);
    SpeechRecognition.stopListening();
    
    // Process any remaining transcript
    if (lastTranscript && lastTranscript.trim().length >= 3) {
      console.log('🛑 Processing final transcript before stopping...');
      handleVoiceInput(lastTranscript.trim());
    }
    
    // Clear timeouts and reset
    if (speechTimeout) {
      clearTimeout(speechTimeout);
    }
    resetTranscript();
    setLastTranscript('');
    setIsProcessingSpeech(false);
    
    // Cancel any ongoing request
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    
    console.log('🛑 Voice chat stopped - continuous loop disabled');
    console.log('🛑'.repeat(30) + '\n');
  };

  const startContinuousMode = () => {
    console.log('\n🔄 STARTING CONTINUOUS VOICE CHAT');
    console.log('🔄'.repeat(40));
    console.log(`   STT Engine: ${useElevenLabsSTT ? 'ElevenLabs' : 'Browser'}`);
    console.log(`   Language: ${currentLanguage}`);
    console.log('🔄'.repeat(40) + '\n');
    
    // Use ElevenLabs STT if enabled
    if (useElevenLabsSTT) {
      startElevenLabsContinuousMode();
      return;
    }

    // Fallback to browser speech recognition
    // Check if speech recognition is supported
    if (!speechRecognitionSupported) {
      setError('Speech recognition is not supported in your browser. Please use Chrome, Edge, or Safari.');
      return;
    }

    // Reset any previous transcript
    resetTranscript();
    setLastTranscript('');
    setContinuousMode(true);
    setIsListening(true);
    
    // Configure speech recognition language based on user selection
    let speechRecognitionLang = 'en-US'; // Default to English for better compatibility
    
    if (currentLanguage === 'auto') {
      speechRecognitionLang = 'en-US'; // Use English recognition by default
      console.log(`🎤 Auto-detect mode: Using English recognition (best compatibility)`);
    } else if (currentLanguage === 'hin') {
      speechRecognitionLang = 'hi-IN'; // Hindi recognition
      console.log(`🎤 Hindi mode: Using Hindi recognition`);
    } else if (currentLanguage === 'tam') {
      speechRecognitionLang = 'ta-IN'; // Tamil recognition
      console.log(`🎤 Tamil mode: Using Tamil recognition`);
    } else if (currentLanguage === 'mal') {
      speechRecognitionLang = 'ml-IN'; // Malayalam recognition
      console.log(`🎤 Malayalam mode: Using Malayalam recognition`);
    } else if (currentLanguage === 'eng') {
      speechRecognitionLang = 'en-US'; // English recognition
      console.log(`🎤 English mode: Using English recognition`);
    } else {
      speechRecognitionLang = currentLanguage; // Use selected language as-is
      console.log(`🎤 Using language: ${currentLanguage}`);
    }
    
    console.log(`🎤 Starting continuous mode with language: ${speechRecognitionLang}`);
    console.log(`📌 Mode: ${currentLanguage === 'auto' ? 'AUTOMATIC (English Recognition - will auto-detect response language)' : currentLanguage}`);
    
    try {
      SpeechRecognition.startListening({ 
        continuous: true, 
        language: speechRecognitionLang,
        interimResults: true
      });
      console.log('✅ Continuous speech recognition started! Please speak...');
      console.log('💡 IMPORTANT: Allow microphone access when browser asks!');
      console.log('💬 Speak clearly and wait 2 seconds after speaking');
    } catch (error) {
      console.error('❌ Error starting continuous mode:', error);
      setError('Error starting voice chat. Please allow microphone permissions and try again.');
      setTimeout(() => setError(''), 5000);
    }
  };

  const clearConversation = async () => {
    try {
      // Stop all ongoing processes
      if (isListening) {
        SpeechRecognition.stopListening();
      }
      
      // Reset all states
      setIsListening(false);
      setContinuousMode(false);
      setIsRecording(false);
      setIsProcessingSpeech(false);
      setIsLoading(false);
      setIsSpeaking(false);
      setIsBotSpeaking(false);
      setMicrophoneMuted(false);
      setLastTranscript('');
      setError('');
      setSuccess('');
      
      // Reset transcript
      resetTranscript();
      
      // Stop speaking and cancel any ongoing requests
      stopSpeaking();
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
      
      console.log('🧹 Clearing conversation...');
      const response = await axios.post(`${API_BASE_URL}/clear-conversation`, {}, {
        timeout: 5000, // 5 second timeout
        headers: {
          'Content-Type': 'application/json'
        }
      });
      console.log('✅ Clear conversation response:', response.data);
      
      if (response.data.success) {
        // Clear conversation but keep greeting
        setConversationHistory([]);
        // Reset greeting spoken flag when clearing
        greetingSpokenRef.current = false;
        // Re-add greeting after clearing
        setTimeout(() => {
          loadInitialGreeting();
        }, 100);
        setSuccess('Conversation cleared!');
        setTimeout(() => setSuccess(''), 3000);
      } else {
        setError('Failed to clear conversation on server');
      }
    } catch (error) {
      console.error('❌ Error clearing conversation:', error);
      
      // Fallback: Clear conversation locally even if backend fails
      setConversationHistory([]);
      // Reset greeting spoken flag when clearing
      greetingSpokenRef.current = false;
      // Re-add greeting after clearing
      setTimeout(() => {
        loadInitialGreeting();
      }, 100);
      
      if (error.response) {
        // Server responded with error status
        setError(`Backend error, but conversation cleared locally: ${error.response.data?.detail || error.response.statusText}`);
      } else if (error.request) {
        // Request was made but no response received
        setError('Cannot connect to server, but conversation cleared locally. Please check if the backend is running.');
      } else {
        // Something else happened
        setError(`Error connecting to server, but conversation cleared locally: ${error.message}`);
      }
      
      // Clear error after 5 seconds
      setTimeout(() => setError(''), 5000);
    }
  };



  // Dedicated function to handle automatic conversation flow restart (Phone-call like interaction)
  const restartConversationFlow = () => {
    console.log('\n📞 PHONE-CALL MODE: RESTARTING CONVERSATION FLOW');
    console.log('='.repeat(60));
    console.log(`   continuousMode: ${continuousMode}`);
    console.log(`   conversationFlowActive: ${conversationFlowActive}`);
    console.log(`   isProcessingSpeech: ${isProcessingSpeech}`);
    console.log(`   isLoading: ${isLoading}`);
    console.log(`   isRecording: ${isRecording}`);
    console.log(`   isSpeaking: ${isSpeaking}`);
    console.log('='.repeat(60));
    
    if (!continuousMode || !conversationFlowActive) {
      console.log('⚠️ Continuous mode not active, skipping restart');
      return;
    }
    
    // Reset all states to ensure clean start
    setIsProcessingSpeech(false);
    setIsLoading(false);
    setIsRecording(false);
    setIsListening(false);
    setIsSpeaking(false);
    
    // Phone-call like interaction: Immediate restart after TTS completion
    console.log('📞 Phone-call mode: Starting next recording immediately...');
    setTimeout(() => {
      console.log('📞 Starting next recording cycle for phone-call interaction...');
      if (useElevenLabsSTT) {
        startElevenLabsRecordingChunk();
      } else {
        startListening();
      }
    }, 500); // Reduced delay for more natural phone-call experience
  };

  const detectLanguage = (text) => {
    // Language detection for English, Hindi, Tamil, and Malayalam
    if (/[\u0900-\u097F]/.test(text)) return 'hi-IN'; // Hindi (Devanagari script)
    if (/[\u0B80-\u0BFF]/.test(text)) return 'ta-IN'; // Tamil
    if (/[\u0D00-\u0D7F]/.test(text)) return 'ml-IN'; // Malayalam
    return 'en-US'; // Default to English
  };

  const speakText = async (text) => {
    if (!text || text.trim().length === 0) {
      return;
    }

    try {
      console.log('🔊 TTS: Starting ElevenLabs TTS request IMMEDIATELY...');
      console.log('   Text:', text.substring(0, 100) + (text.length > 100 ? '...' : ''));
      
      // Stop any currently playing audio IMMEDIATELY
      if (currentAudioRef.current) {
        currentAudioRef.current.pause();
        currentAudioRef.current = null;
      }
      
      // Call backend TTS endpoint - start immediately, don't wait
      const responsePromise = axios.post(
        `${API_BASE_URL}/text-to-speech`,
        { text: text },
        { responseType: 'blob' }
      );
      
      // Wait for response and immediately start processing
      const response = await responsePromise;
      
      // Create audio element IMMEDIATELY with preload settings
      const audioUrl = URL.createObjectURL(response.data);
      const audio = new Audio(audioUrl);
      
      // CRITICAL: Set audio properties for immediate playback
      audio.preload = 'auto';
      audio.volume = 1.0;
      
      // CRITICAL: Track if we've already started playing to prevent double-play
      // Must be declared here so it's accessible to event handlers
      let hasStartedPlaying = false;
      
      // Set up event handlers BEFORE playing
      currentAudioRef.current = audio;
      
      // Add a fallback timeout in case onended doesn't fire (Phone-call mode)
      let fallbackTimeout = null;
      if (continuousMode && conversationFlowActive) {
        fallbackTimeout = setTimeout(() => {
          console.log('📞 Phone-call fallback timeout triggered - restarting conversation flow');
          setIsSpeaking(false);
          setIsBotSpeaking(false);
          setMicrophoneMuted(false);
        }, 8000); // 8 seconds for better reliability
      }
      
      // CRITICAL: Set state IMMEDIATELY when audio loads (before playing)
      audio.oncanplaythrough = () => {
        if (!hasStartedPlaying) {
          console.log('🔊 TTS audio ready to play - starting IMMEDIATELY...');
          hasStartedPlaying = true;
          
          // CRITICAL: Ensure STT is stopped before playing
          if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
            console.log('🛑 Stopping active recording before TTS plays');
            try {
              mediaRecorderRef.current.stop();
              if (audioStreamRef.current) {
                audioStreamRef.current.getTracks().forEach(track => track.stop());
                audioStreamRef.current = null;
              }
            } catch (e) {
              console.log('⚠️ Error stopping recorder:', e);
            }
          }
          
          // Don't wait - start playing as soon as audio is ready
          audio.play().catch(err => {
            console.error('❌ Error playing audio:', err);
            hasStartedPlaying = false; // Allow retry
          });
        }
      };
      
      audio.onplay = () => {
        console.log('🔊 TTS started speaking - ENFORCING STT MUTE...');
        setIsSpeaking(true);
        setIsBotSpeaking(true);
        setMicrophoneMuted(true);
        
        // CRITICAL: Force stop any active recording immediately
        if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
          console.log('🛑 FORCE STOPPING active recording during TTS');
          try {
            mediaRecorderRef.current.stop();
            if (audioStreamRef.current) {
              audioStreamRef.current.getTracks().forEach(track => {
                track.stop();
                console.log('🔇 Force stopped audio track');
              });
              audioStreamRef.current = null;
            }
          } catch (e) {
            console.log('⚠️ Error force stopping recorder:', e);
          }
        }
        
        // Stop browser speech recognition if active
        if (!useElevenLabsSTT && isListening) {
          console.log('🛑 Stopping browser speech recognition during TTS');
          SpeechRecognition.stopListening();
          setIsListening(false);
        }
        
        // Additional safety: Clear any pending audio processing
        setIsProcessingSpeech(false);
        setIsRecording(false);
      };
      
      audio.onended = () => {
        console.log('🔊 TTS finished speaking - keeping STT muted for 2 seconds to prevent echo...');
        
        // CRITICAL: Ensure all recording is stopped
        if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
          console.log('🛑 Final check: Stopping any remaining recording');
          try {
            mediaRecorderRef.current.stop();
            if (audioStreamRef.current) {
              audioStreamRef.current.getTracks().forEach(track => track.stop());
              audioStreamRef.current = null;
            }
          } catch (e) {
            console.log('⚠️ Error stopping recorder on TTS end:', e);
          }
        }
        
        // Clean up audio first
        URL.revokeObjectURL(audioUrl);
        if (currentAudioRef.current === audio) {
          currentAudioRef.current = null;
        }
        
        // Clear fallback timeout
        if (fallbackTimeout) {
          clearTimeout(fallbackTimeout);
          fallbackTimeout = null;
        }
        
        // CRITICAL: Keep microphone muted for 2 seconds after TTS ends
        // This prevents STT from picking up TTS echo or immediate noise
        setIsSpeaking(false);
        setIsBotSpeaking(false);
        
        // Delay unmuting to prevent immediate recording
        setTimeout(() => {
          console.log('🔊 Safe to unmute - TTS echo period passed');
          setMicrophoneMuted(false);
          
          // RELIABLE RESTART: Force restart after safe unmute period
          if (continuousMode && conversationFlowActive) {
            setTimeout(() => {
              console.log('🔄 FORCE RESTART: Starting next recording after TTS safety period...');
              if (useElevenLabsSTT) {
                startElevenLabsRecordingChunk();
              } else {
                startListening();
              }
            }, 500); // Small delay after unmute
          }
        }, 2000); // 2 second delay to ensure TTS echo is gone
      };
      
      audio.onerror = (error) => {
        console.log('🔊 TTS error occurred - UNMUTING STT IMMEDIATELY...', error);
        setIsSpeaking(false);
        setIsBotSpeaking(false);
        setMicrophoneMuted(false);
        
        // Clean up
        URL.revokeObjectURL(audioUrl);
        if (currentAudioRef.current === audio) {
          currentAudioRef.current = null;
        }
        
        // Clear fallback timeout
        if (fallbackTimeout) {
          clearTimeout(fallbackTimeout);
          fallbackTimeout = null;
        }
        
        // Let useEffect handle the restart automatically
        console.log('📞 TTS error - useEffect will handle next recording cycle');
      };
      
      // CRITICAL: Try to play immediately - don't wait for canplaythrough
      // If audio is already loaded, play() will start immediately
      // If not loaded yet, oncanplaythrough will trigger play()
      try {
        // Check if audio is already ready
        if (audio.readyState >= 3) { // HAVE_FUTURE_DATA or HAVE_ENOUGH_DATA
          console.log('🔊 Audio already loaded - playing IMMEDIATELY');
          hasStartedPlaying = true;
          await audio.play();
          console.log('✅ TTS audio playback started immediately');
        } else {
          console.log('⏳ Audio not ready yet - will play when ready (oncanplaythrough)');
          // oncanplaythrough will handle play() when ready
        }
      } catch (playError) {
        // If play fails (e.g., browser autoplay policy), wait for audio to load
        console.log('⚠️ Immediate play failed, waiting for audio to load...', playError);
        hasStartedPlaying = false; // Allow oncanplaythrough to retry
        // oncanplaythrough will handle play() when ready
      }
      
    } catch (error) {
      console.error('❌ Error with ElevenLabs TTS:', error);
      setIsSpeaking(false);
      setIsBotSpeaking(false);
      setMicrophoneMuted(false);
    }
  };

  const speakMessage = (text) => {
    speakText(text);
  };

  const submitCurrentSpeech = () => {
    if (lastTranscript && lastTranscript.trim().length >= 3 && !isProcessingSpeech) {
      setIsProcessingSpeech(true);
      handleVoiceInput(lastTranscript.trim());
      resetTranscript();
      setLastTranscript('');
      setIsProcessingSpeech(false);
      
      // Clear timeout
      if (speechTimeout) {
        clearTimeout(speechTimeout);
      }
    }
  };

  const stopSpeaking = () => {
    if (currentAudioRef.current) {
      currentAudioRef.current.pause();
      currentAudioRef.current.currentTime = 0;
      currentAudioRef.current = null;
      setIsSpeaking(false);
      setIsBotSpeaking(false);
      
      // Unmute microphone after TTS stops
      if (microphoneMuted) {
        console.log('🔊 Unmuting microphone after TTS stopped');
        setMicrophoneMuted(false);
      }
    }
  };

  // Enhanced function to mute microphone during TTS to prevent feedback
  const muteMicrophoneDuringTTS = () => {
    console.log('🔇 ENHANCED: Muting microphone during TTS to prevent feedback');
    setMicrophoneMuted(true);
    setIsBotSpeaking(true);
    
    // Stop any active recording immediately
    if (useElevenLabsSTT && mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
      console.log('🛑 Stopping ElevenLabs recording during TTS');
      mediaRecorderRef.current.stop();
    } else if (!useElevenLabsSTT && isListening) {
      console.log('🛑 Stopping browser speech recognition during TTS');
      SpeechRecognition.stopListening();
      setIsListening(false);
    }
    
    // Additional safety: Clear any pending audio processing
    setIsProcessingSpeech(false);
    setIsRecording(false);
  };

  // Enhanced function to unmute microphone after TTS with proper delays
  const unmuteMicrophoneAfterTTS = () => {
    console.log('🔊 ENHANCED: Unmuting microphone after TTS completed');
    
    // First, ensure TTS is completely stopped
    if (isSpeaking || isBotSpeaking) {
      console.log('⚠️ TTS still speaking, waiting for complete stop...');
      setTimeout(() => unmuteMicrophoneAfterTTS(), 500);
      return;
    }
    
    // Reset all TTS-related states
    setIsSpeaking(false);
    setIsBotSpeaking(false);
    
    // Wait additional time to ensure no audio feedback
    setTimeout(() => {
      console.log('🔊 Safe to unmute - reactivating microphone');
      setMicrophoneMuted(false);
      
      // Let useEffect handle the restart automatically instead of manual restart
      console.log('📞 TTS finished - useEffect will handle next recording cycle');
    }, 1500); // Increased delay to ensure TTS audio has completely finished
  };

  // Groq Whisper STT functions (replacing ElevenLabs)
  const startElevenLabsRecording = async () => {
    console.log('\n' + '='.repeat(80));
    console.log('🎙️ STARTING GROQ WHISPER RECORDING');
    console.log('='.repeat(80));
    
    // Prevent duplicate recording if continuous mode is active
    if (continuousMode) {
      console.log('⚠️ Continuous mode is active, skipping regular recording to prevent duplicates');
      return;
    }
    
    try {
      console.log('📱 Requesting microphone access...');
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      console.log('✅ Microphone access granted!');
      
      // Check available MIME types
      const mimeTypes = [
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/ogg;codecs=opus',
        'audio/mp4'
      ];
      
      let selectedMimeType = mimeTypes[0];
      for (const mimeType of mimeTypes) {
        if (MediaRecorder.isTypeSupported(mimeType)) {
          selectedMimeType = mimeType;
          console.log(`✅ Using MIME type: ${mimeType}`);
          break;
        }
      }
      
      // Create MediaRecorder with webm format
      const recorder = new MediaRecorder(stream, {
        mimeType: selectedMimeType
      });
      
      console.log('📹 MediaRecorder created successfully');
      console.log(`   - MIME Type: ${selectedMimeType}`);
      console.log(`   - Language: ${currentLanguage}`);
      console.log(`   - State: ${recorder.state}`);
      
      audioChunksRef.current = [];
      
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
          console.log(`📦 Audio chunk received: ${event.data.size} bytes`);
        }
      };
      
      recorder.onstop = async () => {
        console.log('⏹️ Recording stopped');
        console.log(`📊 Total chunks collected: ${audioChunksRef.current.length}`);
        
        const audioBlob = new Blob(audioChunksRef.current, { type: selectedMimeType });
        console.log(`📦 Audio blob created: ${audioBlob.size} bytes (${(audioBlob.size / 1024).toFixed(2)} KB)`);
        
        // Clear chunks immediately to prevent reuse
        audioChunksRef.current = [];
        
        await sendAudioToElevenLabs(audioBlob);
        
        // Stop all tracks
        stream.getTracks().forEach(track => {
          track.stop();
          console.log('🔇 Audio track stopped');
        });
        
        setIsRecording(false);
        setIsListening(false);
      };
      
      recorder.start();
      console.log('▶️ Recording started!');
      
      mediaRecorderRef.current = recorder;
      setIsRecording(true);
      setIsListening(true);
      console.log('='.repeat(80) + '\n');
    } catch (error) {
      console.error('❌ Error starting recording:', error);
      console.error('Error details:', {
        name: error.name,
        message: error.message,
        stack: error.stack
      });
      console.log('='.repeat(80) + '\n');
      setError('Error accessing microphone. Please allow microphone permissions.');
    }
  };

  const stopElevenLabsRecording = () => {
    console.log('\n🛑 STOPPING ELEVENLABS RECORDING');
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      console.log(`   Current state: ${mediaRecorderRef.current.state}`);
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      setIsListening(false);
      console.log('✅ Recording stop signal sent\n');
    } else {
      console.log('⚠️ MediaRecorder not active or not initialized\n');
    }
  };

  const sendAudioToElevenLabs = async (audioBlob) => {
    console.log('\n' + '='.repeat(80));
    console.log('📤 SENDING AUDIO TO GROQ WHISPER');
    console.log('='.repeat(80));
    
    // Prevent duplicate processing
    if (isProcessingSpeech || isLoading) {
      console.log('⚠️ Already processing audio, skipping duplicate request');
      return;
    }
    
    try {
      setIsLoading(true);
      setIsProcessingSpeech(true);
      
      console.log('📊 Audio Blob Details:');
      console.log(`   - Size: ${audioBlob.size} bytes (${(audioBlob.size / 1024).toFixed(2)} KB)`);
      console.log(`   - Type: ${audioBlob.type}`);
      console.log(`   - Language: ${currentLanguage}`);
      
      // Skip processing if audio is too small (likely silence)
      if (audioBlob.size < 2000) {
        console.log('⚠️ Audio too small, likely silence - skipping transcription');
        return;
      }
      
      const formData = new FormData();
      formData.append('file', audioBlob, 'audio.webm');
      formData.append('language_preference', currentLanguage);
      
      console.log('📡 FormData prepared:');
      console.log(`   - file: audio.webm (${audioBlob.size} bytes)`);
      console.log(`   - language_preference: ${currentLanguage}`);
      console.log(`   - API endpoint: ${API_BASE_URL}/speech-to-text`);
      
      console.log('\n⏳ Sending request to backend...');
      const startTime = Date.now();
      
      const response = await axios.post(`${API_BASE_URL}/speech-to-text`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        timeout: 15000, // 15 second timeout
      });
      
      const endTime = Date.now();
      const duration = ((endTime - startTime) / 1000).toFixed(2);
      
      console.log(`✅ Response received in ${duration} seconds`);
      console.log('📦 Response data:', {
        success: response.data.success,
        hasText: !!response.data.text,
        textLength: response.data.text ? response.data.text.length : 0,
        message: response.data.message
      });
      
      if (response.data.success && response.data.text && response.data.text.trim().length > 0) {
        const transcribedText = response.data.text.trim();
        console.log('\n' + '-'.repeat(80));
        console.log('📝 TRANSCRIPTION RESULT:');
        console.log('-'.repeat(80));
        console.log(`✅ Text: "${transcribedText}"`);
        console.log(`📏 Length: ${transcribedText.length} characters`);
        console.log('-'.repeat(80));
        
        // ENHANCED Language filtering with user preference enforcement (Groq Whisper)
        
        // Check for background noise markers (case-insensitive check)
        const lowerText = transcribedText.toLowerCase();
        const isBackgroundNoise = lowerText.includes('(music)') || 
                                 lowerText.includes('music)') || 
                                 lowerText.includes('(crosstalk)') ||
                                 lowerText.includes('(traffic noise)') ||
                                 lowerText.includes('(background noise)') ||
                                 lowerText.includes('Background noise') ||
                                 lowerText.includes('(mechanical') ||
                                 lowerText.includes('(rushing water)') ||
                                 lowerText.includes('(bruit de vent fort)') ||
                                 lowerText.includes('(背景噪音)') ||
                                 lowerText.includes('(wind') ||
                                 lowerText.includes('wind blowing') ||
                                 lowerText.includes('(wind blowing)') ||
                                 lowerText.includes('blowing wind') ||
                                 // Double parentheses patterns (STT artifacts)
                                 lowerText.match(/^\(\(.*\)\)$/) ||
                                 lowerText.match(/^\(\(.*\)/) ||
                                 lowerText.match(/^\(.*\)\)$/) ||
                                 // Specific foreign language STT artifacts
                                 (lowerText.includes('balon') && lowerText.includes('pelancongan')) ||
                                 (lowerText.includes('balon') && lowerText.includes('digerakkan')) ||
                                 lowerText.includes('(balon') ||
                                 lowerText.includes('(pelancongan') ||
                                 lowerText.includes('(digerakkan') ||
                                 lowerText.match(/^\([^)]{1,30}\)$/); // Any short text in parentheses (STT noise markers)
        
        // CRITICAL: Filter out TTS feedback patterns - phrases that sound like system messages, not user speech
        const isTTSFeedback = lowerText.includes('this is a demonstration') ||
                             lowerText.includes('this is a demo') ||
                             lowerText.includes('demonstration for') ||
                             lowerText.includes('demo for') ||
                             lowerText.includes('this is an example') ||
                             lowerText.includes('sample text') ||
                             lowerText.includes('test message') ||
                             lowerText.startsWith('this is ') && (lowerText.includes('demonstration') || lowerText.includes('demo') || lowerText.includes('example') || lowerText.includes('sample'));
        
        if (isBackgroundNoise) {
          console.log('🚫 Rejecting background noise transcription');
          return;
        }
        
        // CRITICAL: Reject TTS feedback patterns
        if (isTTSFeedback) {
          console.log('🚫 Rejecting TTS feedback/echo transcription:', transcribedText);
          console.log('   This looks like system/TTS audio picked up by microphone, not user speech');
          return;
        }
        
        // ENHANCED: Language-specific filtering based on user selection
        if (currentLanguage !== 'auto') {
          // User selected a specific language - be very strict
          console.log(`🔒 Language lock mode: ${currentLanguage} - checking transcription compliance`);
          
          let isCorrectLanguage = false;
          
          if (currentLanguage === 'eng') {
            // English only - must be primarily Latin characters
            const englishChars = /[A-Za-z]/g;
            const otherScriptChars = /[\u0900-\u097F\u0B80-\u0BFF\u0D00-\u0D7F]/g;
            const englishMatches = (transcribedText.match(englishChars) || []).length;
            const otherMatches = (transcribedText.match(otherScriptChars) || []).length;
            
            isCorrectLanguage = englishMatches > 0 && otherMatches === 0;
            
            if (!isCorrectLanguage) {
              console.log('🚫 Rejecting: User selected English Only but transcription contains non-English text');
              console.log(`   English chars: ${englishMatches}, Other script chars: ${otherMatches}`);
              return;
            }
          } else if (currentLanguage === 'hin') {
            // Hindi only - must contain Devanagari script
            const hindiChars = /[\u0900-\u097F]/g;
            const hindiMatches = (transcribedText.match(hindiChars) || []).length;
            
            isCorrectLanguage = hindiMatches > 0;
            
            if (!isCorrectLanguage) {
              console.log('🚫 Rejecting: User selected Hindi Only but transcription contains no Hindi text');
              return;
            }
          } else if (currentLanguage === 'tam') {
            // Tamil only - must contain Tamil script
            const tamilChars = /[\u0B80-\u0BFF]/g;
            const tamilMatches = (transcribedText.match(tamilChars) || []).length;
            
            isCorrectLanguage = tamilMatches > 0;
            
            if (!isCorrectLanguage) {
              console.log('🚫 Rejecting: User selected Tamil Only but transcription contains no Tamil text');
              return;
            }
          } else if (currentLanguage === 'mal') {
            // Malayalam only - must contain Malayalam script
            const malayalamChars = /[\u0D00-\u0D7F]/g;
            const malayalamMatches = (transcribedText.match(malayalamChars) || []).length;
            
            isCorrectLanguage = malayalamMatches > 0;
            
            if (!isCorrectLanguage) {
              console.log('🚫 Rejecting: User selected Malayalam Only but transcription contains no Malayalam text');
              return;
            }
          }
        }
        
        // General script validation (only for auto mode or as backup)
        // Strict allowed characters: ONLY English, Hindi, Tamil, Malayalam
        const allowedChars = /^[0-9A-Za-z\s\.,!\?\-:;'"()\/\u0900-\u097F\u0B80-\u0BFF\u0D00-\u0D7F]+$/;
        
        // Comprehensive list of disallowed scripts (all languages EXCEPT the 4 supported)
        const disallowedScripts = [
          /[\u0400-\u04FF]/,      // Cyrillic (Russian, etc.)
          /[\u0600-\u06FF]/,      // Arabic
          /[\u0750-\u077F]/,      // Arabic Supplement
          /[\u08A0-\u08FF]/,      // Arabic Extended-A
          /[\u0980-\u09FF]/,      // Bengali
          /[\u0A00-\u0A7F]/,      // Gurmukhi (Punjabi)
          /[\u0A80-\u0AFF]/,      // Gujarati
          /[\u0B00-\u0B7F]/,      // Oriya
          // Note: Tamil (\u0B80-\u0BFF) is ALLOWED - NOT in disallowed list
          /[\u0C00-\u0C7F]/,      // Telugu
          /[\u0C80-\u0CFF]/,      // Kannada
          // Note: Malayalam (\u0D00-\u0D7F) is ALLOWED - NOT in disallowed list
          /[\u0D80-\u0DFF]/,      // Sinhala
          /[\u0E00-\u0E7F]/,      // Thai
          /[\u0E80-\u0EFF]/,      // Lao
          /[\u0F00-\u0FFF]/,      // Tibetan
          /[\u1000-\u109F]/,      // Myanmar
          /[\u1780-\u17FF]/,      // Khmer
          /[\u4E00-\u9FFF]/,      // CJK Unified Ideographs (Chinese, Japanese Kanji)
          /[\u3040-\u309F]/,      // Hiragana
          /[\u30A0-\u30FF]/,      // Katakana
          /[\uAC00-\uD7AF]/,      // Hangul (Korean)
          /[\u0590-\u05FF]/,      // Hebrew
          /[\u0370-\u03FF]/,      // Greek
          /[\u1E00-\u1EFF]/,      // Latin Extended Additional
          /[\u0100-\u017F]/,      // Latin Extended-A (accents, etc. - we only want basic Latin)
        ];
        
        // Check if text contains ANY disallowed script
        const hasDisallowedScript = disallowedScripts.some(script => script.test(transcribedText));
        
        if (hasDisallowedScript) {
          console.log('🚫 Rejecting transcription with unsupported language script');
          console.log('   Only English, Hindi, Tamil, and Malayalam are supported');
          return;
        }
        
        // Final strict check: text must match ONLY allowed characters
        if (!allowedChars.test(transcribedText)) {
          console.log('🚫 Rejecting transcription: contains characters not in supported languages');
          console.log('   Supported: English, Hindi (Devanagari), Tamil, Malayalam');
          return;
        }
        
        // Validate transcription quality
        if (transcribedText.length < 3) {
          console.log('⚠️ Transcription too short, skipping');
          return;
        }
        
        // Check for duplicate messages
        if (conversationHistory.length > 0 && 
            conversationHistory[conversationHistory.length - 1].content === transcribedText) {
          console.log('⚠️ Duplicate message detected, skipping');
          return;
        }
        
        setLastTranscript(transcribedText);
        
        // IMPROVED Dedupe: prevent sending similar text twice within 10 seconds
        // This catches cases like "The terms..." vs "What are the terms..."
        const nowTs = Date.now();
        let isSimilarText = false;
        
        if (lastSentTextRef.current && nowTs - lastSentAtRef.current < 10000) {
          const prevText = lastSentTextRef.current.toLowerCase().trim();
          const currText = transcribedText.toLowerCase().trim();
          
          // Exact match
          if (prevText === currText) {
            isSimilarText = true;
          }
          // Check if one is contained in the other (catches partial transcriptions)
          else if (prevText.includes(currText) || currText.includes(prevText)) {
            // Only consider similar if they share at least 70% of words
            const prevWords = prevText.split(/\s+/).filter(w => w.length > 2);
            const currWords = currText.split(/\s+/).filter(w => w.length > 2);
            const commonWords = prevWords.filter(w => currWords.includes(w));
            const similarity = commonWords.length / Math.max(prevWords.length, currWords.length);
            if (similarity >= 0.7) {
              isSimilarText = true;
            }
          }
          // Check word overlap (catches rephrased but similar queries)
          else {
            const prevWords = new Set(prevText.split(/\s+/).filter(w => w.length > 2));
            const currWords = new Set(currText.split(/\s+/).filter(w => w.length > 2));
            const commonWords = [...prevWords].filter(w => currWords.has(w));
            const totalUniqueWords = new Set([...prevWords, ...currWords]).size;
            const similarity = commonWords.length / totalUniqueWords;
            
            // If more than 75% word overlap, consider it duplicate
            if (similarity >= 0.75) {
              isSimilarText = true;
            }
          }
        }
          
        if (isSimilarText) {
          console.log('🚫 Similar/duplicate transcription detected within window, skipping send');
          console.log(`   Previous: "${lastSentTextRef.current}"`);
          console.log(`   Current:  "${transcribedText}"`);
          console.log(`   Time diff: ${((nowTs - lastSentAtRef.current) / 1000).toFixed(1)}s`);
          return; // Exit early, don't send
        }
        
        // CRITICAL: Stop ALL recording IMMEDIATELY when valid transcription detected
        // This prevents duplicate transcriptions and picking up TTS feedback
        console.log('🛑 CRITICAL: Stopping ALL recording immediately to prevent duplicates and TTS feedback...');
        if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
          console.log('🛑 FORCE STOPPING active MediaRecorder immediately');
          try {
            mediaRecorderRef.current.stop();
          } catch (e) {
            console.log('⚠️ Error stopping recorder:', e);
          }
        }
        // CRITICAL: Stop all audio tracks IMMEDIATELY - prevents any new recording
        if (audioStreamRef.current) {
          audioStreamRef.current.getTracks().forEach(track => {
            track.stop();
            console.log('🔇 FORCE STOPPED audio track to prevent duplicate recording and TTS feedback');
          });
          audioStreamRef.current = null;
        }
        
        // CRITICAL: Set states IMMEDIATELY to prevent ANY new recording chunks
        setIsRecording(false);
        setIsProcessingSpeech(true); // Mark as processing to block new recordings
        setIsSpeaking(true); // Mark as speaking to block new recordings
        setIsBotSpeaking(true); // Mark bot as speaking
        setMicrophoneMuted(true); // Mute immediately - stays muted until TTS finishes
        console.log('🔇 Microphone IMMEDIATELY muted - will stay muted until TTS completes');
        
        // If not duplicate, proceed with sending
        {
          // Ensure greeting exists before sending user input
          // BUT don't reload if greeting was already spoken (to prevent duplicate TTS)
          if (conversationHistory.length === 0 && !greetingSpokenRef.current) {
            console.log('⚠️ Conversation empty before sending - ensuring greeting is present');
            await loadInitialGreeting();
            await new Promise(resolve => setTimeout(resolve, 100));
          }
          
          // Send the transcribed text to the chat
          console.log('💬 Sending transcribed text to chat...');
          await handleVoiceInput(transcribedText);
          lastSentTextRef.current = transcribedText;
          lastSentAtRef.current = nowTs;
          console.log('✅ Text sent to chat successfully');
        }
        
        // Clear the transcript after sending to chat
        setLastTranscript('');
      } else {
        console.log('ℹ️ No valid transcription (likely silence or background noise)');
        // Don't show error for empty transcriptions in continuous mode
        if (!continuousMode) {
          setError('Speech not recognized. Please try speaking more clearly.');
        }
      }
      
      console.log('='.repeat(80) + '\n');
    } catch (error) {
      console.error('\n' + '❌'.repeat(40));
      console.error('ERROR WITH ELEVENLABS STT');
      console.error('❌'.repeat(40));
      console.error('Error details:', {
        name: error.name,
        message: error.message,
        response: error.response?.data,
        status: error.response?.status
      });
      
      if (error.response) {
        console.error('Backend response error:');
        console.error(`   Status: ${error.response.status}`);
        console.error(`   Detail: ${error.response.data?.detail}`);
      } else if (error.request) {
        console.error('No response received from backend');
        console.error('   Check if backend is running on port 8000');
      } else {
        console.error('Request setup error:', error.message);
      }
      
      console.error('='.repeat(80) + '\n');
      
      // Only show error if not in continuous mode or if it's a serious error
      if (!continuousMode || error.response?.status >= 500) {
        setError(error.response?.data?.detail || 'Error transcribing audio with ElevenLabs');
      }
    } finally {
      setIsLoading(false);
      setIsProcessingSpeech(false);
      
      // Reset recording state after processing
      if (continuousMode && conversationFlowActive) {
        console.log('🔄 Processing complete, ready for next recording...');
        setIsRecording(false);
        // Keep isListening=true for continuous mode so useEffect can trigger next cycle
        console.log('🔄 States reset - useEffect will handle next recording cycle automatically');
        // The useEffect will handle triggering the next recording cycle
        // No manual restart needed - this prevents competing mechanisms
      }
    }
  };

  // Continuous mode with Groq Whisper
  const startElevenLabsContinuousMode = () => {
    console.log('\n' + '🔄'.repeat(40));
    console.log('🎤 STARTING GROQ WHISPER CONTINUOUS MODE');
    console.log('🔄'.repeat(40));
    console.log(`   Language: ${currentLanguage}`);
    console.log(`   Chunk duration: 4 seconds`);
    console.log('🔄'.repeat(40) + '\n');
    
    // Reset all states first
    setIsRecording(false);
    setIsProcessingSpeech(false);
    setIsLoading(false);
    setIsSpeaking(false);
    setLastTranscript('');
    setError('');
    
    // Set continuous mode and start recording
    setContinuousMode(true);
    setConversationFlowActive(true);
    setIsListening(true);
    
    // Start the first recording chunk immediately
    console.log('🔄 Starting first recording chunk...');
    startElevenLabsRecordingChunk();
    
    // Test: Log state after a short delay to verify continuous mode is set
    setTimeout(() => {
      console.log('🧪 TEST: Continuous mode state check:');
      console.log(`   continuousMode: ${continuousMode}`);
      console.log(`   isListening: ${isListening}`);
      console.log(`   isRecording: ${isRecording}`);
    }, 1000);
  };

  const startElevenLabsRecordingChunk = async () => {
    console.log('\n📹 Starting new recording chunk...');
    console.log(`   Current states: isRecording=${isRecording}, isProcessingSpeech=${isProcessingSpeech}, isLoading=${isLoading}, isSpeaking=${isSpeaking}, microphoneMuted=${microphoneMuted}, isBotSpeaking=${isBotSpeaking}`);
    
    // CRITICAL: Prevent multiple simultaneous recordings
    if (isRecording) {
      console.log('⚠️ Already recording, skipping new chunk');
      return;
    }
    
    // CRITICAL: Additional safety checks
    if (isProcessingSpeech || isLoading) {
      console.log('⚠️ Still processing previous request, skipping new chunk');
      return;
    }
    
    // CRITICAL: Ensure continuous mode is active before proceeding
    if (!continuousMode) {
      console.log('⚠️ Continuous mode not active, skipping chunk recording');
      return;
    }
    
    // CRITICAL: Prevent recording when microphone is muted (during TTS)
    if (microphoneMuted || isBotSpeaking || isSpeaking) {
      console.log('⚠️ Microphone muted or bot speaking, skipping new chunk to prevent feedback');
      return;
    }
    
    // CRITICAL: Additional check for conversation flow
    if (!conversationFlowActive) {
      console.log('⚠️ Conversation flow not active, skipping chunk recording');
      return;
    }
    
    try {
      // Extra guard: never start recording while TTS is speaking (in case state flags desync)
      if (isSpeaking || isBotSpeaking) {
        console.log('⚠️ TTS is currently speaking, skipping recording start to avoid feedback');
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      console.log('✅ Microphone access granted for chunk');
      
      // Store stream reference so we can stop it later
      audioStreamRef.current = stream;
      
      // Check available MIME types
      const mimeTypes = [
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/ogg;codecs=opus',
        'audio/mp4'
      ];
      
      let selectedMimeType = mimeTypes[0];
      for (const mimeType of mimeTypes) {
        if (MediaRecorder.isTypeSupported(mimeType)) {
          selectedMimeType = mimeType;
          break;
        }
      }
      
      const recorder = new MediaRecorder(stream, {
        mimeType: selectedMimeType
      });
      
      console.log(`📹 Recorder created with ${selectedMimeType}`);
      
      audioChunksRef.current = [];
      
      // Variables for silence detection
      let silenceStartTime = null;
      let lastAudioTime = Date.now();
      const SILENCE_THRESHOLD = 1500; // 1.5 seconds of silence (more responsive)
      const MAX_RECORDING_TIME = 30000; // 30 seconds maximum
      
      // Create audio context for silence detection
      const audioContext = new (window.AudioContext || window.webkitAudioContext)();
      const analyser = audioContext.createAnalyser();
      const microphone = audioContext.createMediaStreamSource(stream);
      microphone.connect(analyser);
      
      analyser.fftSize = 256;
      const bufferLength = analyser.frequencyBinCount;
      const dataArray = new Uint8Array(bufferLength);
      
      // Function to check for silence
      const checkSilence = () => {
        analyser.getByteFrequencyData(dataArray);
        
        // Calculate average volume
        let sum = 0;
        for (let i = 0; i < bufferLength; i++) {
          sum += dataArray[i];
        }
        const average = sum / bufferLength;
        
        const currentTime = Date.now();
        
        if (average > 15) { // Audio detected (increased sensitivity)
          lastAudioTime = currentTime;
          silenceStartTime = null;
          console.log(`🎤 Audio detected (volume: ${average.toFixed(1)})`);
        } else if (silenceStartTime === null) {
          silenceStartTime = currentTime;
          console.log(`🔇 Silence started at ${new Date().toLocaleTimeString()}`);
        }
        
        // Check if we've had silence for too long
        if (silenceStartTime && (currentTime - silenceStartTime) > SILENCE_THRESHOLD) {
          console.log('🔇 Silence detected, stopping recording...');
          if (recorder.state === 'recording') {
            recorder.stop();
          }
          return;
        }
        
        // Check if we've been recording too long
        if (currentTime - lastAudioTime > MAX_RECORDING_TIME) {
          console.log('⏰ Maximum recording time reached, stopping...');
          if (recorder.state === 'recording') {
            recorder.stop();
          }
          return;
        }
        
        // Continue checking if still recording
        if (recorder.state === 'recording') {
          requestAnimationFrame(checkSilence);
        }
      };
      
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
          console.log(`📦 Chunk data: ${event.data.size} bytes`);
        }
      };
      
      recorder.onstop = async () => {
        console.log('⏹️ Recording stopped');
        
        // Clean up audio context
        audioContext.close();
        
        const audioBlob = new Blob(audioChunksRef.current, { type: selectedMimeType });
        console.log(`📊 Audio blob size: ${audioBlob.size} bytes (${(audioBlob.size / 1024).toFixed(2)} KB)`);
        
        // Clear chunks immediately to prevent reuse
        audioChunksRef.current = [];
        
        // Only process if blob is large enough (has actual audio)
        if (audioBlob.size > 1000) {
          console.log('✅ Audio size valid, sending to ElevenLabs...');
          await sendAudioToElevenLabs(audioBlob);
        } else {
          console.log('⚠️ Audio chunk too small, skipping (silence or no audio)');
        }
        
        // Always stop the current stream first
        console.log('🔇 Stopping current audio tracks');
        stream.getTracks().forEach(track => track.stop());
        audioStreamRef.current = null; // Clear stream reference
        
        // Let the useEffect handle the next recording cycle
        if (continuousMode && conversationFlowActive) {
          console.log('🔄 Continuous mode active, useEffect will handle next recording...');
          // Ensure states are properly reset for next cycle
          setIsRecording(false);
          // Keep isListening=true for continuous mode so useEffect can trigger next cycle
        } else {
          console.log('🛑 Continuous mode stopped, not starting next chunk');
        }
      };
      
      recorder.start();
      console.log('▶️ Recording started - speak naturally, will auto-stop after 1.5 seconds of silence or 30 seconds max');
      
      mediaRecorderRef.current = recorder;
      setIsRecording(true);
      setIsListening(true);
      
      // Start silence detection
      checkSilence();
      
    } catch (error) {
      console.error('❌ Error starting recording chunk:', error);
      console.error('Error details:', {
        name: error.name,
        message: error.message,
        stack: error.stack
      });
      setError('Error accessing microphone. Please allow microphone permissions.');
      setContinuousMode(false);
    }
  };

  const stopElevenLabsContinuousMode = () => {
    console.log('\n' + '🛑'.repeat(40));
    console.log('STOPPING GROQ WHISPER CONTINUOUS MODE');
    console.log('🛑'.repeat(40));
    
    // CRITICAL: Stop continuous mode first to prevent new recordings
    setContinuousMode(false);
    setConversationFlowActive(false);
    
    // CRITICAL: Stop any active recording immediately
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      console.log(`   Current recorder state: ${mediaRecorderRef.current.state}`);
      mediaRecorderRef.current.stop();
      console.log('✅ Recording stopped');
    } else {
      console.log('⚠️ No active recording to stop');
    }
    
    // CRITICAL: Stop any active TTS immediately
    if (currentAudioRef.current) {
      currentAudioRef.current.pause();
      currentAudioRef.current = null;
      console.log('✅ TTS stopped');
    }
    
    // CRITICAL: Reset all states to prevent any lingering processes
    setIsListening(false);
    setIsRecording(false);
    setIsProcessingSpeech(false);
    setIsLoading(false);
    setIsBotSpeaking(false);
    setIsSpeaking(false);
    setMicrophoneMuted(false);
    
    // Clear any pending timeouts
    if (speechTimeout) {
      clearTimeout(speechTimeout);
      setSpeechTimeout(null);
    }
    
    // Reset transcript
    setLastTranscript('');
    
    console.log('🛑 Continuous mode stopped - all states reset, loop will not continue');
    console.log('🛑'.repeat(40) + '\n');
  };


  return (
    <div className="app-container">
      <div className="main-container">
        <header className="header">
          <h1 className="title">🎙️ Voice Bot with Watsonx Orchestrate LLM</h1>
          <p className="subtitle">Voice Agent</p>
        </header>

        <div className="content">
          {/* Left Panel - Controls and Status */}
          <div className="left-panel">
            <div className="status-bar">
              <div className={`status-indicator ${isAuthenticated ? 'authenticated' : 'not-authenticated'}`}>
                {isAuthenticated ? '✅ Ready' : '❌ Not Authenticated'}
              </div>
            <div className="status-info">
              <div>💬 Messages: {conversationHistory.length}</div>
              <div className="speech-recognition-status">
                {speechRecognitionSupported ? '🎤 Speech Recognition: Ready' : '❌ Speech Recognition: Not Supported'}
              </div>
              <div className="language-selector">
                <label htmlFor="language-select">🌐 Language: </label>
                <select 
                  id="language-select"
                  value={currentLanguage}
                  onChange={(e) => setCurrentLanguage(e.target.value)}
                  disabled={isListening}
                >
                  <option value="auto">Auto Detect (All Supported Languages)</option>
                  <option value="eng">English Only (Prevents Other Languages)</option>
                  <option value="hin">Hindi Only (Prevents Other Languages)</option>
                  <option value="tam">Tamil Only (Prevents Other Languages)</option>
                  <option value="mal">Malayalam Only (Prevents Other Languages)</option>
                </select>
                {currentLanguage !== 'auto' && (
                  <div className="language-lock-indicator">
                    🔒 Language locked to {currentLanguage === 'eng' ? 'English' : currentLanguage === 'hin' ? 'Hindi' : currentLanguage === 'tam' ? 'Tamil' : 'Malayalam'} only
                  </div>
                )}
              </div>
              <div className="stt-engine-selector">
                <label htmlFor="stt-engine-select">🎙️ STT Engine: </label>
                <select 
                  id="stt-engine-select"
                  value={useElevenLabsSTT ? 'elevenlabs' : 'browser'}
                  onChange={(e) => setUseElevenLabsSTT(e.target.value === 'elevenlabs')}
                  disabled={isListening}
                >
                  <option value="elevenlabs">Groq Whisper (Best for Mixed Languages)</option>
                  <option value="browser">Browser (Basic)</option>
                </select>
              </div>
            </div>
            </div>

            {error && <div className="error-message">{error}</div>}
            {success && <div className="success-message">{success}</div>}

            <div className="voice-controls">
              <button
                className="btn btn-primary"
                onClick={startContinuousMode}
                disabled={!isAuthenticated || isListening || isRecording || isProcessingSpeech}
              >
                {isLoading ? <div className="loading-spinner" /> : <FaMicrophone />}
                Start Phone-Call Mode
              </button>

              <button
                className="btn btn-secondary"
                onClick={stopListening}
                disabled={!isListening}
              >
                <FaStop />
                End Phone-Call
              </button>

              <button 
                className="btn btn-success" 
                onClick={submitCurrentSpeech}
                disabled={!isListening || !lastTranscript || isProcessingSpeech}
              >
                <FaPlay />
                Send Current Speech
              </button>

              <button className="btn btn-danger" onClick={clearConversation}>
                <FaTrash />
                Clear Conversation
              </button>
            </div>

          </div>

          {/* Center Panel - Conversation Dashboard */}
          <div className="center-panel">
            <div className="conversation-container">
            {conversationHistory.length === 0 ? (
              <div className="empty-state">
                <FaRobot size={48} className="empty-state-icon" />
                <p>No conversation yet. Start by clicking 'Start Voice Chat' or speaking!</p>
              </div>
            ) : (
              conversationHistory.map((message, index) => (
                <div className="message-container" key={index}>
                  {message.role === 'user' ? (
                    <>
                      <div style={{ flex: 1 }}></div>
                      <div className="message-bubble user-message">
                        <div>{message.content}</div>
                      </div>
                      <div className="avatar user-avatar">
                        <FaUser />
                      </div>
                    </>
                  ) : (
                    <>
                      <div className="avatar assistant-avatar">
                        <FaRobot />
                      </div>
                      <div className="message-bubble assistant-message">
                        <div>{message.content}</div>
                      </div>
                    </>
                  )}
                </div>
              ))
            )}
            
            {/* Interruption indicator */}
            {isListening && lastTranscript && isSpeaking && (
              <div className="message-container">
                <div className="avatar assistant-avatar">
                  <FaRobot />
                </div>
                <div className="message-bubble assistant-message interruption-indicator">
                  <div>🔄 Interrupting current response...</div>
                </div>
              </div>
            )}
            
            <div ref={conversationEndRef} />
            </div>
          </div>

          {/* Right Panel - Speech Status */}
          <div className="right-panel">
            {/* Speech Status Indicator */}
            {isListening && (
              <div className="speech-status-section">
                <h4>🎤 Speech Status:</h4>
                <div className="speech-status">
                  {lastTranscript ? (
                    <div className="speech-detected">
                      <div className="speech-indicator">
                        <FaMicrophone style={{ color: '#28a745', animation: 'pulse 1s infinite' }} />
                      {useElevenLabsSTT ? 
                        (microphoneMuted || isBotSpeaking ? '🔇 Microphone muted during TTS to prevent feedback' : 
                         isRecording ? '📞 Phone-Call Mode: Recording - speak naturally, auto-stops after 1.5s silence' : 
                         isProcessingSpeech ? '📞 Phone-Call Mode: Processing with Groq Whisper...' : 
                         '📞 Phone-Call Mode: Waiting for next input...') :
                        (microphoneMuted || isBotSpeaking ? '🔇 Microphone muted during TTS to prevent feedback' :
                         isSpeaking ? 'Interrupting bot...' : 'Detecting speech...')
                      }
                        {currentLanguage === 'auto' && (
                          <span className="auto-detect-badge">🌐 Mixed Lang</span>
                        )}
                      </div>
                      <div className="current-transcript">
                        "{lastTranscript}"
                      </div>
                    </div>
                  ) : (
                    <div className="speech-waiting">
                      <FaMicrophone style={{ color: isRecording ? '#28a745' : '#6c757d' }} />
                      {useElevenLabsSTT ? 
                        (microphoneMuted || isBotSpeaking ? '🔇 Microphone muted during TTS to prevent feedback' :
                         isRecording ? '📞 Phone-Call Mode: Recording with Groq Whisper... (auto-stops after 1.5s silence)' : 
                         isProcessingSpeech ? '📞 Phone-Call Mode: Processing speech...' : 
                         continuousMode ? '📞 Phone-Call Mode: Waiting for next input...' : 'Waiting for speech...') :
                        (microphoneMuted || isBotSpeaking ? '🔇 Microphone muted during TTS to prevent feedback' : 'Waiting for speech...')
                      }
                      {currentLanguage === 'auto' && (
                        <span className="auto-detect-badge">🌐 Mixed Lang</span>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default App; 