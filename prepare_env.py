import yaml
import sys

input_file = '/home/lmh/VGM-GS-S4C/vgm-gs-s4c.yml'
base_env_file = '/home/lmh/VGM-GS-S4C/environment_base.yml'
req_file = '/home/lmh/VGM-GS-S4C/requirements_fixed.txt'

with open(input_file, 'r') as f:
    data = yaml.safe_load(f)

# Extract conda dependencies
conda_deps = []
pip_deps = []

for dep in data['dependencies']:
    if isinstance(dep, dict) and 'pip' in dep:
        pip_deps = dep['pip']
    else:
        conda_deps.append(dep)

# Create environment_base.yml
env_data = {
    'name': data['name'],
    'channels': data['channels'],
    'dependencies': conda_deps + ['pip'] # Ensure pip is in conda deps
}

with open(base_env_file, 'w') as f:
    yaml.dump(env_data, f, default_flow_style=False)

# Process pip dependencies
fixed_pip_deps = []
for dep in pip_deps:
    # Fix spconv and cumm to match cu121
    if 'spconv-cu124' in dep:
        dep = dep.replace('spconv-cu124', 'spconv-cu121')
    if 'cumm-cu124' in dep:
        dep = dep.replace('cumm-cu124', 'cumm-cu121')
    
    fixed_pip_deps.append(dep)

# Write requirements.txt
with open(req_file, 'w') as f:
    f.write("--extra-index-url https://download.pytorch.org/whl/cu121\n")
    for dep in fixed_pip_deps:
        f.write(dep + '\n')

print("Generated environment_base.yml and requirements_fixed.txt")
