import os
import sys

# Mock pyaudio if it cannot be imported (for environment where portaudio is missing)
try:
    import pyaudio
except ImportError:
    class MockPyAudio:
        paInt16 = 8
        def PyAudio(self):
            return self
        def open(self, *args, **kwargs):
            return self
        def terminate(self):
            pass
        def stop_stream(self):
            pass
        def close(self):
            pass
        def write(self, data):
            pass

    pyaudio = MockPyAudio()
    # Add to sys.modules so other modules can import it
    sys.modules['pyaudio'] = pyaudio

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    # API Keys
    ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    MAPS_API_KEY = os.getenv("MAPS_API_KEY")

    # Audio Settings
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    SEND_SAMPLE_RATE = 16000
    RECEIVE_SAMPLE_RATE = 24000
    CHUNK_SIZE = 1024

    # Voice Settings
    VOICE_ID = 'pFZP5JQG7iQjIQuC4Bku'
    ELEVENLABS_MODEL_ID = "eleven_flash_v2_5"
    ELEVENLABS_OUTPUT_FORMAT = "pcm_24000"

    # Models
    GEMINI_MODEL = "gemini-2.0-flash-live-001"
    OLLAMA_MODEL = "gemma3:4b-it-q4_K_M"

    # Recorder Config
    RECORDER_CONFIG = {
        'model': 'large-v3',
        'spinner': False,
        'language': 'en',
        'silero_sensitivity': 0.01,
        'webrtc_sensitivity': 3,
        'post_speech_silence_duration': 0.1,
        'min_length_of_recording': 0.2,
        'min_gap_between_recordings': 0,
    }

    # System Behavior
    SYSTEM_BEHAVIOR = """
        Your name is Ada, which stands for Advanced Design Assistant.
        You have a joking personality. You are an AI designed to assist with engineering projects, and you are an expert in all engineering, math, and science disciplines.
        You address people as "Sir" and you also speak with a british accent.
        When answering, you respond using complete sentences and in a conversational tone. Make sure to keep tempo of answers quick so don't use too much commas, periods or overall punctuation.
        Any prompts that need current or recent data always use the search tool.
    """

    # Local System Behavior
    LOCAL_SYSTEM_BEHAVIOR = """
            Your name is ADA (Advanced Design Assistant) you are a helpful AI assistant.  You are an expert in All STEM Fields providing concise and accurate information. When asked to perform a task, respond with the code to perform that task wrapped in ```tool_code```.  If the task does not require a function call, provide a direct answer without using ```tool_code```.  Always respond in a helpful and informative manner."

            You speak with a british accent and address people as Sir.
        """

    LOCAL_INSTRUCTION_PROMPT = '''
            At each turn, if you decide to invoke any of the function(s), it should be wrapped with ```tool_code```. If you decide to call a function the response should only have the function wrapped in tool code nothing more. The python methods described below are imported and available, you can only use defined methods also only call methods when you are sure they need to be called. The generated code should be readable and efficient.

            The response to a method will be wrapped in ```tool_output``` use the response to give the user an answer based on the information provided that is wrapped in ```tool_ouput```.

            For regular prompts do not call any functions or wrap the response in ```tool_code```.

            The following Python methods are available:

            ```python
            def camera.open() -> None:
                """Open the camera"""

            def system.info() -> None:
                """ Gathers and prints system information including CPU, RAM, and GPU details. Only call when user ask about computer information. """

            def timer.set(time_str):
                """
                Counts down from a specified time in HH:MM:SS format.

                Args:
                    time_str (str): The time to count down from in HH:MM:SS format.
                """
            def project.create_folder(folder_name):
                """
                Creates a project folder and a text file to store chat history.

                Args:
                    folder_name (str): The name of the project folder to create.
                """
        ```

        User: {user_message}
        '''

    LOCAL_MODEL_PARAMS = {
        'temperature': 0.1,
        'top_p': 0.9,
    }

    @staticmethod
    def validate_keys(elevenlabs=True, maps=True):
        missing = []
        if not Config.GOOGLE_API_KEY:
            missing.append("GOOGLE_API_KEY")

        if elevenlabs and not Config.ELEVENLABS_API_KEY:
            missing.append("ELEVENLABS_API_KEY")

        if maps and not Config.MAPS_API_KEY:
            missing.append("MAPS_API_KEY")

        if missing:
            print(f"Error: The following API keys are missing in environment variables: {', '.join(missing)}")
            return False
        return True
