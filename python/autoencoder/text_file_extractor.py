import os

# Initialize variables to keep track of the maximum x and y values
max_x = -float('inf')
max_y = -float('inf')

# Iterate over all the text files in the directory
for filename in os.listdir('/home/eram/Workspaces/jku/computer_vision_project/dump'):
   if filename.endswith('.txt'):
       # Open the file and read the contents
        lines = []
        try:
            with open(os.path.join('/home/eram/Workspaces/jku/computer_vision_project/dump', filename), 'r') as file:
                lines = file.readlines()
        except FileNotFoundError:
            print(f'Warning: File {filename} not found. Skipping...')
            continue
        for line in lines:
            if line.startswith('person pose'):
                parts = line.split('=')[1].split()
                if parts[0].isdigit() and parts[1].isdigit():
                    x, y = float(parts[0]), float(parts[1])
                    # Update the maximum x and y values if necessary
                    max_x = max(max_x, x)
                    max_y = max(max_y, y)

# Print the maximum x and y values
print(f'Maximum x: {max_x}')
print(f'Maximum y: {max_y}')