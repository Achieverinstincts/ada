import ollama
import asyncio
try:
    import pyaudio
except ImportError:
    import ADA.config
    import pyaudio

from RealtimeSTT import AudioToTextRecorder
from RealtimeTTS import TextToAudioStream, SystemEngine, CoquiEngine
import torch
import re
import time
import os
from .WIDGETS import system, timer, project, camera
from .config import Config

class ADA:
    def __init__(self):
        print("initializing...")

        # Check for CUDA availability
        if torch.cuda.is_available():
            self.device = "cuda"
            print("CUDA is available. Using GPU.")
        else:
            self.device = "cpu"
            print("CUDA is not available. Using CPU.")

        self.model = Config.OLLAMA_MODEL
        self.system_behavior = Config.LOCAL_SYSTEM_BEHAVIOR
        self.instruction_prompt_with_function_calling = Config.LOCAL_INSTRUCTION_PROMPT

        self.model_params = Config.LOCAL_MODEL_PARAMS
        self.conversation_history = []

        self.input_queue = asyncio.Queue()
        self.response_queue = asyncio.Queue()
        self.audio_queue = asyncio.Queue()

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
        
        self.response_start_time = None
        self.audio_start_time = None
        #self.engine = CoquiEngine()
        self.engine = SystemEngine()
        self.stream = TextToAudioStream(self.engine)
        self.first_audio_byte_time = None
        self.prompt_start_time = 0

    async def clear_queues(self, text=""):
        """Clears all data from the input, response, and audio queues."""
        queues = [self.input_queue, self.response_queue, self.audio_queue]
        for q in queues:
            while not q.empty():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break  # Queue is empty

    async def input_message(self):
        while True:
            try:
                prompt = await asyncio.to_thread(input, "Enter your message: ")
                if prompt.lower() == "exit":
                    await self.input_queue.put(None)  # Signal to exit
                    break
                await self.clear_queues()
                self.prompt_start_time = time.time() # Ensure prompt_start_time is updated here
                await self.input_queue.put(prompt)
            except Exception as e:
                print(f"Error in input_message: {e}")
                continue  # Continue the loop even if there's an error

    async def send_prompt(self):
        while True:
            try:
                prompt = await self.input_queue.get()
                if prompt is None:
                    break  # Exit loop if None is received
                
                self.response_start_time = time.time() #start timer when prompt is sent
                
                messages = [{"role": "system", "content": self.system_behavior}] + self.conversation_history + [{"role": "user", "content": self.instruction_prompt_with_function_calling.format(user_message=prompt)}]
                try:
                    response = ollama.chat(model=self.model, messages=messages, stream=True)
                    full_response = ""
                    in_function_call = False
                    function_call = ""

                    for chunk in response:
                        chunk_content = chunk['message']['content']
                        if chunk_content == "```":
                            if in_function_call == True:
                                in_function_call = False
                                function_call += "```"
                                tool_output = self.extract_tool_call(function_call)

                                messages = [{"role": "system", "content": self.system_behavior}] + self.conversation_history + [{"role": "user", "content": self.instruction_prompt_with_function_calling.format(user_message=tool_output)}]
                                
                                response = ollama.chat(model=self.model, messages=messages, stream=True)
                                for chunk in response:
                                    chunk_content = chunk['message']['content']
                                    print(chunk_content, end="", flush=True)
                                    await self.response_queue.put(chunk_content)
                                print()
                                continue
                            else:
                               in_function_call = True

                        if in_function_call == False:
                            await self.response_queue.put(chunk_content)
                            await asyncio.sleep(0)
                        else:
                            function_call += chunk_content                        
                        if chunk_content:
                            print(chunk_content, end="", flush=True) #print chunks on same line
                            full_response += chunk_content
                    print() # new line
                    self.conversation_history.append({"role": "user", "content": prompt})
                    self.conversation_history.append({"role": "assistant", "content": full_response})

                except Exception as e:
                    print(f"An error occurred in send_prompt: {e}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"Unexpected error in send_prompt: {e}")

            finally:  # Ensure the sentinel value is added even if an error occurs
                await self.response_queue.put(None)

    def extract_tool_call(self, text):
        import io
        from contextlib import redirect_stdout

        pattern = r"```tool_code\s*(.*?)\s*```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            code = match.group(1).strip()
            # Capture stdout in a string buffer
            f = io.StringIO()
            with redirect_stdout(f):
                try:
                    # Caution: eval is dangerous. In a real scenario, consider safer alternatives or sandboxing.
                    result = eval(code)
                except Exception as e:
                    print(f"Error evaluating tool code: {e}")
                    result = f"Error: {e}"

            output = f.getvalue()
            r = result if output == '' else output
            return f'```tool_output\n{str(r).strip()}\n```'''
        return None

    async def tts(self):
        while True:
            chunk = await self.response_queue.get()
            if chunk == None:
                continue
            if self.first_audio_byte_time is None and self.prompt_start_time != 0:
                self.first_audio_byte_time = time.time()
                time_to_first_audio = self.first_audio_byte_time - self.prompt_start_time
                print(f"Time from prompt to first audio byte: {time_to_first_audio:.4f} seconds")
            self.stream.feed(chunk)
            self.stream.play_async()

    async def stt(self):
        if self.recorder is None:
            print("Audio recorder is not initialized.")
            return

        while True:
            try:
                text = await asyncio.to_thread(self.recorder.text)
                await self.clear_queues()
                await self.input_queue.put(text)
                self.prompt_start_time = time.time() # Ensure prompt_start_time is updated here as well (for STT)
                print(text)
            except Exception as e:
                print(f"Error in listen: {e}")
                continue  # Continue the loop even if there's an error
