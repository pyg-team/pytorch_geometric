# PyG in C++

This example traces a PyG graph isomorphism network (GIN) with TorchScript
and runs it in C++. The trace captures single-graph inference with a dense
edge index. This path uses only built-in PyTorch operators, so the executable
links directly to LibTorch.

Install PyTorch and PyG in your Python environment. You also need CMake 3.18
or newer and a C++20 compiler. From `examples/cpp`, run the following commands
to build against the same PyTorch installation used to export the model.

```sh
python save_model.py
cmake -S . -B build -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build
./build/hello-world model.pt
```

The example prints `output tensor shape: [1, 16]` for a single graph.
