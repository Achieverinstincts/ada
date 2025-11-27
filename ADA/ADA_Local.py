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
from .WIDGETS import system, timer, project, camera, to_do_list, app_control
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

        # Updated instruction prompt to include new tools
        self.instruction_prompt_with_function_calling = '''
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
            def to_do_list.add_task(task: str) -> str:
                """Adds a task to the to-do list."""

            def to_do_list.delete_task(task: str) -> str:
                """Deletes a task from the to-do list."""

            def to_do_list.list_tasks() -> str:
                """Returns the current to-do list as a string."""

            def app_control.open_app(app_name: str) -> str:
                """Opens the specified application (e.g., 'notepad', 'calculator')."""

            def app_control.close_app(app_name: str) -> str:
                """Closes the specified application."""
        ```

        User: {user_message}
        '''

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
                self.prompt_start_time = time.time()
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

                                # Send tool output back to model
                                messages = [{"role": "system", "content": self.system_behavior}] + self.conversation_history + [{"role": "user", "content": self.instruction_prompt_with_function_calling.format(user_message=f"Tool Output: {tool_output}")}]
                                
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
                    # Ensure modules are imported locally if eval relies on them being in scope,
                    # but they are imported at module level so it should be fine.
                    result = eval(code)
                except Exception as e:
                    print(f"Error evaluating tool code: {e}")
                    result = f"Error: {e}"

            output = f.getvalue()
            # If function returns a value (like add_task), usage of eval prints it if it was printed inside function?
            # No, to_do_list functions return strings now.
            # So `result` will hold the return string. `output` will be empty unless print was called.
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
                self.prompt_start_time = time.time()
                print(text)
            except Exception as e:
                print(f"Error in listen: {e}")
                continue  # Continue the loop even if there's an error
