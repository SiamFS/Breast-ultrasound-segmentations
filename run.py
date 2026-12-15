"""
Start every step of the project from one place

Menu:           python run.py
Short command:  python run.py train
With settings:  python run.py train --run_name test --epochs 20
"""
import os
import shlex
import subprocess
import sys

PROJECT = os.path.dirname(os.path.abspath(__file__))

# Name, what it does, command
STEPS = [
    ('prepare', 'Resize the images and create the split', ['prepare_data.py']),
    ('cross', 'Cross-validation, trains 5 models (50 minutes)', ['cross_validate.py']),
    ('train', 'Train the final model (10 minutes)', ['train.py']),
    ('val', 'Evaluate on the validation set and save all plots', ['evaluate.py', '--split', 'val']),
    ('test', 'Evaluate on the test set, only at the end', ['evaluate.py', '--split', 'test']),
    ('predict', 'Predict the images in test_images', ['predict.py']),
    ('app', 'Start the Gradio demo, Ctrl+C to stop', ['app.py']),
    ('check', 'Run the automatic tests (2 minutes)', ['-m', 'pytest', '-q'])
]

# Examples for the extra settings
EXAMPLES = {'prepare': '--image_size 256', 'predict': '--images my_scan.png', 'check': 'tests/test_model.py'}

# ------------------- HELPER FUNCTIONS -------------------

def get_python():
    """Use the Python of the project if there is one"""
    for path in ['.venv/Scripts/python.exe', '.venv/bin/python']:
        path = os.path.join(PROJECT, path)
        if os.path.exists(path):
            return path
    return sys.executable


def run_command(command):
    """Run one file and wait until it is finished"""
    try:
        return subprocess.run([get_python()] + command, cwd=PROJECT).returncode
    except KeyboardInterrupt:
        print("\nStopped")
        return 1


def find_step(choice):
    """Find a step by number or name"""
    for number, (name, _, command) in enumerate(STEPS, start=1):
        if choice in [str(number), name]:
            return name, command
    return None, None

# ------------------- MENU -------------------

def show_menu():
    """Print all steps"""
    print("\nBREAST ULTRASOUND SEGMENTATION\n")
    for number, (name, text, _) in enumerate(STEPS, start=1):
        print(f"  {number}  {name:<9}{text}")
    print("  0  exit\n")


def menu():
    """Ask what to run until the user exits"""
    while True:
        show_menu()
        choice = input("Choose a number or name: ").strip().lower()

        if choice in ['0', 'exit']:
            return 0

        name, command = find_step(choice)
        if name is None:
            print("Please choose a number or name from the list.")
            continue

        # Settings only for this run, the others come from config.py
        try:
            text = '' if name == 'app' else input(f"Extra settings, for example {EXAMPLES.get(name, '--run_name test')} (Enter for none): ")
            options = shlex.split(text.replace('\\', '/'))  # Windows paths
        except ValueError:
            print("Please close the quotes.")
            continue

        # Looking at the test set again and again makes the result unfair
        if name == 'test' and input("All settings are final? (y/n): ").strip().lower() != 'y':
            continue

        code = run_command(command + options)
        print("\nFinished" if code == 0 else "\nNot finished, read the message above")


def main(arguments):
    """Start the menu or one step"""
    if len(arguments) == 0:
        return menu()

    name, command = find_step(arguments[0])
    if name is None:
        show_menu()
        print("Please choose a number or name from the list, for example: python run.py train")
        return 1
    return run_command(command + arguments[1:])


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except (KeyboardInterrupt, EOFError):
        print("\nBye")
