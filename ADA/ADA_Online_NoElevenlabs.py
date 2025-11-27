# --- Keep necessary imports ---
import asyncio
try:
    import pyaudio # Still needed for RealtimeSTT
except ImportError:
    import ADA.config
    import pyaudio

from RealtimeSTT import AudioToTextRecorder
import torch
import re
from google.genai import types
from google import genai
import os
from google.genai.types import Tool, GoogleSearch
import python_weather
import googlemaps
from datetime import datetime
from RealtimeTTS import TextToAudioStream, SystemEngine
from .config import Config
from .WIDGETS import to_do_list, app_control

class ADA:
    def __init__(self):
        print("initializing...")

        # Validate API Keys
        if not Config.validate_keys(elevenlabs=False, maps=True): # elevenlabs=False because no ElevenLabs
             print("Warning: Missing API keys may cause errors.")

        # Check for CUDA availability
        if torch.cuda.is_available():
            self.device = "cuda"
            print("CUDA is available. Using GPU.")
        else:
            self.device = "cpu"
            print("CUDA is not available. Using CPU.")

        # --- Initialize Google GenAI Client ---
        self.client = genai.Client(api_key=Config.GOOGLE_API_KEY, http_options={'api_version': 'v1beta'})
        self.model = Config.GEMINI_MODEL

        # --- Function Declarations ---
        self.get_weather_func = types.FunctionDeclaration(
            name="get_weather",
            description="Get the current weather conditions (temperature, precipitation, description) for a specified city and state/country (e.g., 'Vinings, GA', 'London, UK').",
            parameters=types.Schema(
                type=types.Type.OBJECT, properties={"location": types.Schema(type=types.Type.STRING, description="The city and state, e.g., San Francisco, CA or Vinings, GA")}, required=["location"]
            )
        )
        self.get_travel_duration_func = types.FunctionDeclaration(
            name="get_travel_duration",
            description="Calculates the estimated travel duration between a specified origin and destination using Google Maps. Considers current traffic for driving mode.",
            parameters=types.Schema(
                type=types.Type.OBJECT, properties={
                    "origin": types.Schema(type=types.Type.STRING, description="The starting address or place name."),
                    "destination": types.Schema(type=types.Type.STRING, description="The destination address or place name."),
                    "mode": types.Schema(type=types.Type.STRING, description="Optional: Mode of transport ('driving', 'walking', etc.). Defaults to 'driving'.")
                }, required=["origin", "destination"]
            )
        )

        # To-Do List Functions
        self.add_task_func = types.FunctionDeclaration(
            name="add_task",
            description="Adds a task to the user's to-do list.",
            parameters=types.Schema(
                type=types.Type.OBJECT, properties={"task": types.Schema(type=types.Type.STRING, description="The task description.")}, required=["task"]
            )
        )
        self.delete_task_func = types.FunctionDeclaration(
            name="delete_task",
            description="Deletes a task from the user's to-do list.",
            parameters=types.Schema(
                type=types.Type.OBJECT, properties={"task": types.Schema(type=types.Type.STRING, description="The task description to remove.")}, required=["task"]
            )
        )
        self.list_tasks_func = types.FunctionDeclaration(
            name="list_tasks",
            description="Lists all tasks in the user's to-do list.",
            parameters=types.Schema(
                type=types.Type.OBJECT, properties={}, # No args needed
            )
        )

        # App Control Functions
        self.open_app_func = types.FunctionDeclaration(
            name="open_app",
            description="Opens a specified application on the user's computer.",
            parameters=types.Schema(
                type=types.Type.OBJECT, properties={"app_name": types.Schema(type=types.Type.STRING, description="The name of the application to open (e.g., 'notepad', 'calculator', 'chrome').")}, required=["app_name"]
            )
        )
        self.close_app_func = types.FunctionDeclaration(
            name="close_app",
            description="Closes a specified application on the user's computer.",
            parameters=types.Schema(
                type=types.Type.OBJECT, properties={"app_name": types.Schema(type=types.Type.STRING, description="The name of the application to close.")}, required=["app_name"]
            )
        )

        self.available_functions = {
            "get_weather": self.get_weather,
            "get_travel_duration": self.get_travel_duration,
            "add_task": to_do_list.add_task,
            "delete_task": to_do_list.delete_task,
            "list_tasks": to_do_list.list_tasks,
            "open_app": app_control.open_app,
            "close_app": app_control.close_app
        }

        # --- Google Search Tool (Grounding) ---
        self.google_search_tool = Tool(
            google_search = GoogleSearch()
        )

        # --- Configuration ---
        self.config = types.LiveConnectConfig(
            system_instruction=types.Content(
                parts=[types.Part(text=Config.SYSTEM_BEHAVIOR)]
            ),
            response_modalities=["TEXT"],
            tools=[self.google_search_tool, types.Tool(code_execution=types.ToolCodeExecution,function_declarations=[
                self.get_weather_func,
                self.get_travel_duration_func,
                self.add_task_func,
                self.delete_task_func,
                self.list_tasks_func,
                self.open_app_func,
                self.close_app_func
                ])]
        )

        # --- Queues ---
        self.input_queue = asyncio.Queue()
        self.response_queue = asyncio.Queue()

        # --- Initialize Recorder and PyAudio ---
        try:
            self.recorder = AudioToTextRecorder(**Config.RECORDER_CONFIG)
        except Exception as e:
            print(f"Error initializing AudioToTextRecorder: {e}")
            self.recorder = None

        try:
            self.pya = pyaudio.PyAudio()
        except Exception as e:
            print(f"Error initializing PyAudio: {e}")
            self.pya = None

        # --- Initialize RealtimeTTS Engine and Stream ---
        print("Initializing TTS Engine...")
        try:
            self.engine = SystemEngine()
            self.stream = TextToAudioStream(self.engine)
            print("TTS Engine Initialized.")
        except Exception as e:
            print(f"Error initializing RealtimeTTS: {e}")
            self.engine = None
            self.stream = None


    # --- Function Implementations ---
    async def get_weather(self, location: str) -> dict | None:
        """ Fetches current weather. """
        async with python_weather.Client(unit=python_weather.IMPERIAL) as client:
            try:
                weather = await client.get(location)
                weather_data = {
                    'location': location,
                    'current_temp_f': weather.temperature,
                    'precipitation': weather.precipitation,
                    'description': weather.description,
                }
                print(f"Weather data fetched: {weather_data}")
                return weather_data
            except Exception as e:
                print(f"Error fetching weather for {location}: {e}")
                return {"error": f"Could not fetch weather for {location}."}

    def _sync_get_travel_duration(self, origin: str, destination: str, mode: str = "driving") -> str:
        """ Synchronous helper for Google Maps API call """
        if not Config.MAPS_API_KEY:
            print("Error: Google Maps API Key is missing or invalid.")
            return "Error: Missing or invalid Google Maps API Key configuration."
        try:
            gmaps = googlemaps.Client(key=Config.MAPS_API_KEY)
            now = datetime.now()
            print(f"Requesting directions: From='{origin}', To='{destination}', Mode='{mode}'")
            directions_result = gmaps.directions(origin, destination, mode=mode, departure_time=now)
            if directions_result:
                leg = directions_result[0]['legs'][0]
                result = f"Duration information not found in response for {mode}."
                if mode == "driving" and 'duration_in_traffic' in leg:
                    duration_text = leg['duration_in_traffic']['text']
                    result = f"Estimated travel duration ({mode}, with current traffic): {duration_text}"
                elif 'duration' in leg:
                    duration_text = leg['duration']['text']
                    result = f"Estimated travel duration ({mode}): {duration_text}"
                print(f"Directions Result: {result}")
                return result
            else:
                print(f"No route found from {origin} to {destination} via {mode}.")
                return f"Could not find a route from {origin} to {destination} via {mode}."
        except googlemaps.exceptions.ApiError as api_err:
             print(f"Google Maps API Error: {api_err}")
             return f"Error contacting Google Maps: {api_err}"
        except Exception as e:
            print(f"An unexpected error occurred during travel duration lookup: {e}")
            return f"An unexpected error occurred: {e}"

    async def get_travel_duration(self, origin: str, destination: str, mode: str = "driving") -> dict:
        """ Async wrapper to get travel duration. """
        print(f"Received request for travel duration from: {origin} to: {destination}, Mode: {mode}")
        if not mode: mode = "driving"
        try:
            result_string = await asyncio.to_thread(self._sync_get_travel_duration, origin, destination, mode)
            return {"duration_result": result_string}
        except Exception as e:
            print(f"Error calling _sync_get_travel_duration via to_thread: {e}")
            return {"duration_result": f"Failed to execute travel duration request: {e}"}


    async def clear_queues(self, text=""):
        """Clears input and response queues."""
        queues = [self.input_queue, self.response_queue]
        for q in queues:
            while not q.empty():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break

    async def input_message(self):
        """ Handles user text input """
        while True:
            try:
                prompt = await asyncio.to_thread(input, "Enter your message: ")
                if prompt.lower() == "exit":
                    await self.input_queue.put(None)
                    print("exit input")
                    break
                await self.clear_queues()
                await self.input_queue.put(prompt)
            except Exception as e:
                print(f"Error in input_message: {e}")
                continue

    async def send_prompt(self):
        """Manages the Gemini conversation session, handling text and tool calls."""
        print("Starting Gemini session manager...")
        try:
            async with self.client.aio.live.connect(model=self.model, config=self.config) as session:
                print("Gemini session connected.")
                while True:
                    message = await self.input_queue.get()
                    if message is None:
                        print("Exit signal received in send_prompt.")
                        break
                    if not session:
                        print("Gemini session is not active.")
                        self.input_queue.task_done(); continue

                    print(f"Sending FINAL text input to Gemini: {message}")
                    await session.send(input=message, end_of_turn=True)
                    print("Final text message sent to Gemini, waiting for response...")

                    async for response in session.receive():
                        try:
                            if response.tool_call:
                                function_call_details = response.tool_call.function_calls[0]
                                tool_call_id = function_call_details.id
                                tool_call_name = function_call_details.name
                                tool_call_args = dict(function_call_details.args)
                                print(f"--- Received Tool Call: {tool_call_name} with args: {tool_call_args} (ID: {tool_call_id}) ---")

                                if tool_call_name in self.available_functions:
                                    function_to_call = self.available_functions[tool_call_name]
                                    try:
                                        # Use asyncio.to_thread for synchronous tools
                                        if asyncio.iscoroutinefunction(function_to_call):
                                            function_result = await function_to_call(**tool_call_args)
                                        else:
                                            function_result = await asyncio.to_thread(function_to_call, **tool_call_args)

                                        func_resp = types.FunctionResponse(
                                            id=tool_call_id, name=tool_call_name, response={"content": function_result}
                                        )
                                        print(f"--- Sending Tool Response for {tool_call_name} (ID: {tool_call_id}) ---")
                                        await session.send(input=func_resp, end_of_turn=False)
                                    except Exception as e: print(f"Error executing function {tool_call_name}: {e}")
                                else: print(f"Error: Unknown function called by Gemini: {tool_call_name}")
                                continue

                            elif response.text:
                                text_chunk = response.text
                                print(text_chunk, end="", flush=True)
                                await self.response_queue.put(text_chunk)

                            elif (response.server_content and response.server_content.model_turn and
                                  response.server_content.model_turn.parts and response.server_content.model_turn.parts[0].executable_code):
                                try:
                                    executable_code = response.server_content.model_turn.parts[0].executable_code
                                    print(f"\n--- Received Executable Code ({str(executable_code.language)}) ---")
                                    print(executable_code.code)
                                    print("------------------------------------------")
                                except Exception: pass

                        except Exception as e: print(f"\nError processing Gemini response chunk: {e}")

                    print("\nEnd of Gemini response stream for this turn.")
                    await self.response_queue.put(None)
                    self.input_queue.task_done()

        except asyncio.CancelledError: print("Gemini session task cancelled.")
        except Exception as e: print(f"Error in Gemini session manager: {e}")
        finally:
            print("Gemini session manager finished.")
            await self.response_queue.put(None)

    async def tts(self):
        """ Feeds text chunks to RealtimeTTS stream for synthesis and playback. """
        if not self.stream:
            print("RealtimeTTS stream not initialized. Cannot perform TTS.")
            return

        print("TTS task started, waiting for text chunks...")
        while True:
            try:
                chunk = await self.response_queue.get()
                if chunk is None:
                    # End of response turn signal
                    print("TTS received end-of-response signal.")
                    self.response_queue.task_done()
                    continue

                if chunk:
                    self.stream.feed(chunk)
                    self.stream.play_async()

                self.response_queue.task_done()

            except asyncio.CancelledError:
                print("TTS task cancelled.")
                if self.stream: self.stream.stop()
                break
            except Exception as e:
                print(f"Error in TTS loop: {e}")
                if self.stream: self.stream.stop()
                await asyncio.sleep(1)

    async def stt(self):
        """ Listens via microphone and puts transcribed text onto input_queue. """
        if self.recorder is None:
            print("Audio recorder (RealtimeSTT) is not initialized.")
            return

        print("Starting Speech-to-Text engine...")
        while True:
            try:
                text = await asyncio.to_thread(self.recorder.text)
                if text:
                    print(f"STT Detected: {text}")
                    await self.clear_queues()
                    await self.input_queue.put(text)
            except asyncio.CancelledError:
                 print("STT task cancelled.")
                 break
            except Exception as e:
                print(f"Error in STT loop: {e}")
                await asyncio.sleep(0.5)
