import os
import subprocess
import platform

def open_app(app_name: str) -> str:
    """
    Opens the specified application.

    Args:
        app_name (str): The name of the application to open.

    Returns:
        str: Status message.
    """
    system = platform.system()
    # app_name = app_name.lower() # Let OS handle case sensitivity

    try:
        if system == "Windows":
            # Uses os.startfile which correctly handles paths/associations and doesn't suffer
            # from 'start' command title issues.
            try:
                os.startfile(app_name)
                return f"Opening {app_name}..."
            except OSError:
                # If direct execution fails, try searching path or common names?
                # For now, just report error.
                return f"Failed to open {app_name}. Make sure it is in your PATH or specify the full path."

        elif system == "Darwin": # macOS
            subprocess.Popen(["open", "-a", app_name])
            return f"Opening {app_name}..."
        elif system == "Linux":
            # Attempt to run the command directly (often works for installed apps like 'firefox', 'gedit')
            # Using shutil.which to check availability could be an improvement
            subprocess.Popen([app_name], start_new_session=True)
            return f"Opening {app_name}..."
        else:
            return f"Unsupported operating system: {system}"
    except Exception as e:
        return f"Failed to open {app_name}: {e}"

def close_app(app_name: str) -> str:
    """
    Closes the specified application.

    Args:
        app_name (str): The name of the application to close.

    Returns:
        str: Status message.
    """
    system = platform.system()

    try:
        if system == "Windows":
            # Taskkill checks image name
            # Assuming app_name roughly matches process name (e.g., notepad -> notepad.exe)
            # If extension missing, try adding .exe? Or just try killing as is.
            target = app_name if app_name.endswith(".exe") else f"{app_name}.exe"
            subprocess.run(["taskkill", "/IM", target, "/F"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Closed {app_name}."
        elif system == "Darwin" or system == "Linux":
            # Pkill matches process name
            subprocess.run(["pkill", "-f", app_name], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Closed {app_name}."
        else:
             return f"Unsupported operating system: {system}"
    except subprocess.CalledProcessError:
        return f"Could not close {app_name}. It might not be running."
    except Exception as e:
        return f"Error closing {app_name}: {e}"
