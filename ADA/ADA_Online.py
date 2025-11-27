import asyncio
import websockets
import json
import base64
try:
    import pyaudio
except ImportError:
    import ADA.config
    import pyaudio
    pass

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
from .config import Config
from .WIDGETS import to_do_list, app_control

class ADA:
    def __init__(self):
        print("initializing...")

        # Validate API Keys
        if not Config.validate_keys(online=True):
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
        self.audio_queue = asyncio.Queue()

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

        # WebSocket connection task
        self.websocket_connection = None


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
                duration_text = "Not available"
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
        if not mode:
            mode = "driving"

        try:
            result_string = await asyncio.to_thread(
                self._sync_get_travel_duration, origin, destination, mode
            )
            return {"duration_result": result_string}

        except Exception as e:
            print(f"Error calling _sync_get_travel_duration via to_thread: {e}")
            return {"duration_result": f"Failed to execute travel duration request: {e}"}


    async def clear_queues(self, text=""):
        """Clears all data from the input, response, and audio queues."""
        queues = [self.input_queue, self.response_queue, self.audio_queue]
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
                    await self.input_queue.put("exit")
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

                    if message.lower() == "exit":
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
                                        # Use asyncio.to_thread for synchronous tools like to_do_list and app_control
                                        if asyncio.iscoroutinefunction(function_to_call):
                                            function_result = await function_to_call(**tool_call_args)
                                        else:
                                            function_result = await asyncio.to_thread(function_to_call, **tool_call_args)

                                        func_resp = types.FunctionResponse(
                                            id=tool_call_id,
                                            name=tool_call_name,
                                            response={"content": function_result}
                                        )
                                        print(f"--- Sending Tool Response for {tool_call_name} (ID: {tool_call_id}) ---")
                                        await session.send(input=func_resp, end_of_turn=False)

                                    except Exception as e:
                                        print(f"Error executing function {tool_call_name}: {e}")
                                else:
                                    print(f"Error: Unknown function called by Gemini: {tool_call_name}")
                                continue

                            elif response.text:
                                text_chunk = response.text
                                print(text_chunk, end="", flush=True)
                                await self.response_queue.put(text_chunk)

                            elif (response.server_content and
                                  response.server_content.model_turn and
                                  response.server_content.model_turn.parts and
                                  response.server_content.model_turn.parts[0].executable_code):
                                try:
                                    executable_code = response.server_content.model_turn.parts[0].executable_code
                                    code_string = executable_code.code
                                    language = str(executable_code.language)
                                    print(f"\n--- Received Executable Code ({language}) ---")
                                    print(code_string)
                                    print("------------------------------------------")
                                except (AttributeError, IndexError, TypeError) as e:
                                    pass

                        except Exception as e:
                             print(f"\nError processing Gemini response chunk: {e}")

                    print("\nEnd of Gemini response stream for this turn.")
                    await self.response_queue.put(None)
                    self.input_queue.task_done()

        except asyncio.CancelledError:
            print("Gemini session task cancelled.")
        except Exception as e:
            print(f"Error in Gemini session manager: {e}")
        finally:
            print("Gemini session manager finished.")

    async def tts(self):
        """ Send text to ElevenLabs API and stream the returned audio. """
        uri = f"wss://api.elevenlabs.io/v1/text-to-speech/{Config.VOICE_ID}/stream-input?model_id={Config.ELEVENLABS_MODEL_ID}&output_format={Config.ELEVENLABS_OUTPUT_FORMAT}"
        while True:
            print("Attempting to connect to ElevenLabs WebSocket...")
            try:
                async with websockets.connect(uri) as websocket:
                    print("ElevenLabs WebSocket Connected.")
                    try:
                        await websocket.send(json.dumps({
                            "text": " ",
                            "voice_settings": {"stability": 0.4, "similarity_boost": 0.8, "speed": 1.1},
                            "xi_api_key": Config.ELEVENLABS_API_KEY,
                        }))

                        async def listen():
                            while True:
                                try:
                                    message = await websocket.recv()
                                    data = json.loads(message)
                                    if data.get("audio"):
                                        await self.audio_queue.put(base64.b64decode(data["audio"]))
                                    elif data.get("isFinal"):
                                        pass
                                except websockets.exceptions.ConnectionClosedOK:
                                    print("ElevenLabs connection closed normally by server.")
                                    break
                                except websockets.exceptions.ConnectionClosedError as e:
                                     print(f"ElevenLabs connection closed with error: {e}")
                                     break
                                except json.JSONDecodeError as e:
                                    print(f"JSON Decode Error in ElevenLabs listener: {e}")
                                except asyncio.CancelledError:
                                     print("ElevenLabs listener task cancelled.")
                                     raise
                                except Exception as e:
                                    print(f"Error in ElevenLabs listener: {e}")
                                    break

                        listen_task = asyncio.create_task(listen())

                        try:
                            while True:
                                text = await self.response_queue.get()
                                if text is None:
                                    print("End of text stream signal received for TTS.")
                                    await websocket.send(json.dumps({"text": ""}))
                                    break

                                if text:
                                    await websocket.send(json.dumps({"text": text + " "}))

                                self.response_queue.task_done()

                        except asyncio.CancelledError:
                            print("TTS text sender cancelled.")
                            listen_task.cancel()
                            raise
                        except Exception as e:
                            print(f"Error processing text for TTS: {e}")
                            listen_task.cancel()
                        finally:
                            if not listen_task.done():
                                print("Waiting for TTS listener task to complete...")
                                try:
                                    await asyncio.wait_for(listen_task, timeout=5.0)
                                except asyncio.TimeoutError:
                                    print("Timeout waiting for TTS listener task.")
                                    listen_task.cancel()
                                except asyncio.CancelledError:
                                     print("TTS Listener was already cancelled.")
                                except Exception as e:
                                     print(f"Error awaiting listener task: {e}")


                    except websockets.exceptions.ConnectionClosed as e:
                         print(f"ElevenLabs WebSocket connection closed during operation: {e}")
                    except Exception as e:
                        print(f"Error during ElevenLabs websocket communication: {e}")

            except websockets.exceptions.WebSocketException as e:
                print(f"ElevenLabs WebSocket connection failed: {e}")
            except asyncio.CancelledError:
                 print("TTS main task cancelled.")
                 break
            except Exception as e:
                print(f"Error connecting to ElevenLabs websocket: {e}")

            print("Waiting 5 seconds before attempting ElevenLabs reconnection...")
            await asyncio.sleep(5)

    async def play_audio(self):
        """ Plays audio chunks from the audio_queue. """
        if self.pya is None:
            print("PyAudio is not initialized. Cannot play audio.")
            return

        stream = None
        try:
            print("Opening PyAudio stream...")
            stream = await asyncio.to_thread(
                self.pya.open,
                format=Config.FORMAT,
                channels=Config.CHANNELS,
                rate=Config.RECEIVE_SAMPLE_RATE,
                output=True,
            )
            print("PyAudio stream opened. Waiting for audio chunks...")
            while True:
                try:
                    bytestream = await self.audio_queue.get()
                    if bytestream is None:
                         print("Received None in audio queue, stopping playback loop.")
                         break
                    await asyncio.to_thread(stream.write, bytestream)
                    self.audio_queue.task_done()
                except asyncio.CancelledError:
                    print("Audio playback task cancelled.")
                    break
                except Exception as e:
                    print(f"Error in play_audio loop: {e}")
                    await asyncio.sleep(0.1)

        except pyaudio.PyAudioError as e:
            print(f"PyAudio error opening stream: {e}")
        except Exception as e:
            print(f"Error setting up audio stream: {e}")
        finally:
            if stream:
                print("Closing PyAudio stream...")
                await asyncio.to_thread(stream.stop_stream)
                await asyncio.to_thread(stream.close)
                print("PyAudio stream closed.")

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
