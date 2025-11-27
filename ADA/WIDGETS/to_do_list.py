import json
import os

TODO_FILE = 'todo_list.json'

def _load_list():
    if os.path.exists(TODO_FILE):
        try:
            with open(TODO_FILE, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            return []
    return []

def _save_list(todo_list):
    with open(TODO_FILE, 'w') as f:
        json.dump(todo_list, f, indent=4)

def add_task(task: str) -> str:
    """
    Adds a task to the to-do list.

    Args:
        task (str): The task to add.

    Returns:
        str: Confirmation message.
    """
    todo_list = _load_list()
    if task not in todo_list:
        todo_list.append(task)
        _save_list(todo_list)
        return f"Task '{task}' added to the to-do list."
    return f"Task '{task}' is already in the list."

def delete_task(task: str) -> str:
    """
    Deletes a task from the to-do list.

    Args:
        task (str): The task to delete.

    Returns:
        str: Confirmation message.
    """
    todo_list = _load_list()
    # Case insensitive search for better UX
    for item in todo_list:
        if item.lower() == task.lower():
            todo_list.remove(item)
            _save_list(todo_list)
            return f"Task '{item}' removed from the to-do list."
    return f"Task '{task}' not found in the to-do list."

def list_tasks() -> str:
    """
    Returns the current to-do list.

    Returns:
        str: The formatted to-do list.
    """
    todo_list = _load_list()
    if not todo_list:
        return "Your to-do list is empty."

    result = "Your to-do list:\n"
    for i, task in enumerate(todo_list):
        result += f"{i+1}. {task}\n"
    return result.strip()
