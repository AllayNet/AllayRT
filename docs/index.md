# AllayRT — Allay Runtime

**AllayRT** is a lightweight AI inference engine designed to execute and optimize `.art` models and AI applications efficiently across different hardware backends. 

## Installation

``` python 
pip install AllayRT
```

## Quick Start

``` python 
from AllayRT import AllayRT

# Initialize runtime
art = AllayRT()

# Load .art model
model = art.read_model("model.art")

# Compile model for target device
compiled_model = art.compile_model(model, "CPU")

# Run inference
output = compiled_model.run(img)

```
