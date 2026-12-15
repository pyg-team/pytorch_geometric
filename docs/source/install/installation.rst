Installation
============

:pyg:`PyG` is available for :python:`Python 3.10` to :python:`Python 3.14`.

.. note::
   We do not recommend installation as a root user on your system :python:`Python`.
   Please setup a virtual environment, *e.g.*, via `venv <https://virtualenv.pypa.io/en/latest>`_, :conda:`null` `Anaconda/Miniconda <https://conda.io/projects/conda/en/latest/user-guide/install>`_, or create a `Docker image <https://www.docker.com/>`_.

Quick Start
-----------

.. raw:: html
   :file: quick-start.html

Installation via PyPI
---------------------

From :pyg:`null` **PyG 2.3** onwards, you can install and use :pyg:`PyG` **without any external library** required except for :pytorch:`PyTorch`.
After installing PyTorch, run the following command.

.. code-block:: none

   pip install torch_geometric

Optional C++ and CUDA Extensions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Install ``pyg-lib>=0.11.0`` for compiled graph sampling, clustering, sparse reductions, sparse matrix multiplication, and :class:`~torch_geometric.nn.conv.SplineConv`.
The optional extension requires CPython 3.11 or newer.

.. note::
   Starting with **PyG 2.9 and pyg-lib 0.11.0**, you no longer need any of the four `legacy extensions`_.
   PyG ignores them if they are installed, so you can keep them for other projects.

Installation from Wheels
~~~~~~~~~~~~~~~~~~~~~~~~

The planned PyTorch range for **pyg-lib 0.11** is **2.13 through 2.16**.
Wheels for PyTorch 2.16 are pending.
This range applies only to the optional extension.

Choose a `pyg-lib wheel <https://data.pyg.org/whl>`__ matching your installed :pytorch:`PyTorch` build.
Check the PyTorch and CUDA versions together.

.. code-block:: none

   python -c "import torch; print(torch.__version__, torch.version.cuda)"
   >>> 2.15.0+cu134 13.4

Use ``cpu`` on macOS or when ``torch.version.cuda`` is ``None`` for a CPU build.
Otherwise select the CUDA tag matching the PyTorch build on Linux or Windows.

.. list-table::
   :header-rows: 1

   * - PyTorch
     - ``${TORCH}``
     - ``${CUDA}``
   * - 2.15.*
     - ``2.15.0``
     - ``cpu``, ``cu132``, ``cu134``
   * - 2.14.*
     - ``2.14.0``
     - ``cpu``, ``cu130``, ``cu132``
   * - 2.13.*
     - ``2.13.0``
     - ``cpu``, ``cu130``, ``cu132``

Replace ``${TORCH}`` and ``${CUDA}`` with values from the same row.

.. code-block:: none

   pip install "pyg-lib>=0.11.0" -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html

For example, use the following command for PyTorch 2.15 and CUDA 13.4.

.. code-block:: none

   pip install "pyg-lib>=0.11.0" -f https://data.pyg.org/whl/torch-2.15.0+cu134.html

**ROCm:** The external `pyg-rocm-build repository <https://github.com/Looong01/pyg-rocm-build>`__ provides wheels and detailed instructions on how to install :pyg:`PyG` for ROCm.
If you have any questions about it, please open an issue `here <https://github.com/Looong01/pyg-rocm-build/issues>`__.

Installation from Source
~~~~~~~~~~~~~~~~~~~~~~~~

If the index has no compatible wheel, build `pyg-lib <https://github.com/pyg-team/pyg-lib>`__ from source in the environment where PyTorch is installed.

#. Ensure that your CUDA is setup correctly (optional):

   #. Check if :pytorch:`PyTorch` is installed with CUDA support:

      .. code-block:: none

         python -c "import torch; print(torch.cuda.is_available())"
         >>> True

   #. Add CUDA to :obj:`$PATH` and :obj:`$CPATH` (note that your actual CUDA path may vary from :obj:`/usr/local/cuda`):

      .. code-block:: none

         export PATH=/usr/local/cuda/bin:$PATH
         echo $PATH
         >>> /usr/local/cuda/bin:...

         export CPATH=/usr/local/cuda/include:$CPATH
         echo $CPATH
         >>> /usr/local/cuda/include:...

   #. Add CUDA to :obj:`$LD_LIBRARY_PATH` on Linux and to :obj:`$DYLD_LIBRARY_PATH` on macOS (note that your actual CUDA path may vary from :obj:`/usr/local/cuda`):

      .. code-block:: none

         export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
         echo $LD_LIBRARY_PATH
         >>> /usr/local/cuda/lib64:...

         export DYLD_LIBRARY_PATH=/usr/local/cuda/lib:$DYLD_LIBRARY_PATH
         echo $DYLD_LIBRARY_PATH
         >>> /usr/local/cuda/lib:...

   #. Verify that :obj:`nvcc` is accessible from terminal:

      .. code-block:: none

         nvcc --version
         >>> 13.4

   #. Ensure that :pytorch:`PyTorch` and system CUDA versions match:

      .. code-block:: none

         python -c "import torch; print(torch.version.cuda)"
         >>> 13.4

         nvcc --version
         >>> 13.4

#. Install the build tools and compile pyg-lib.

   .. code-block:: none

      pip install setuptools wheel ninja "cmake>=3.18,<4"
      pip install --no-build-isolation git+https://github.com/pyg-team/pyg-lib.git

In rare cases, CUDA or :python:`Python` path problems can prevent a successful installation.
:obj:`pip` may even signal a successful installation, but execution simply crashes with :obj:`Segmentation fault (core dumped)`.
We collected common installation errors in the `Frequently Asked Questions <installation.html#frequently-asked-questions>`__ subsection.
In case the FAQ does not help you in solving your problem, please create an `issue <https://github.com/pyg-team/pytorch_geometric/issues>`_.
Before, please verify that your CUDA is set up correctly by following the official `installation guide <https://docs.nvidia.com/cuda>`_.

Legacy Extensions
~~~~~~~~~~~~~~~~~

Earlier PyG releases used the following packages for compiled operators.

* `torch-scatter <https://github.com/rusty1s/pytorch_scatter>`__ provided scatter and segment reductions.
* `torch-sparse <https://github.com/rusty1s/pytorch_sparse>`__ provided sparse matrix operations, graph sampling, and the ``SparseTensor`` class.
* `torch-cluster <https://github.com/rusty1s/pytorch_cluster>`__ provided clustering and nearest-neighbor search.
* `torch-spline-conv <https://github.com/rusty1s/pytorch_spline_conv>`__ provided the kernels for :class:`~torch_geometric.nn.conv.SplineConv`.

**PyG 2.9 and later ignore all four packages.**
For compiled operators, install only ``pyg-lib>=0.11.0``.
If your code uses ``torch_sparse.SparseTensor``, switch to :class:`~torch_geometric.EdgeIndex` or :doc:`native PyTorch sparse tensors <../advanced/sparse_tensor>`.

For **PyG 2.8 or earlier**, follow the installation instructions for your release and select the matching `wheels <https://data.pyg.org/whl>`__.
For example, this command installs the optional extensions for `PyG 2.8 <https://pytorch-geometric.readthedocs.io/en/2.8.0/install/installation.html>`__ with PyTorch 2.12 on CPU.

.. code-block:: none

   pip install pyg_lib torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.12.0+cpu.html

Installation via Anaconda
-------------------------

.. warning::
   Conda packages are no longer available since :pytorch:`PyTorch` :obj:`>2.5.0`.
   Please use :obj:`pip` instead.

For earlier :pytorch:`PyTorch` versions (:obj:`torch<=2.5.0`), you can install :pyg:`PyG` via :conda:`null` `Anaconda <https://anaconda.org/pyg/pyg>`_ for all major OS, and CUDA combinations.
If you have not yet installed :pytorch:`PyTorch`, install it via :conda:`null` :obj:`conda install` as described in its `official documentation <https://pytorch.org/get-started/locally/>`_.
Given that you have :pytorch:`PyTorch` installed, run

.. code-block:: none

   conda install pyg -c pyg

If :conda:`null` :obj:`conda` does not pick up the correct CUDA version of :pyg:`PyG`, you can enforce it as follows:

.. code-block:: none

   conda install pyg=*=*cu* -c pyg

.. _install-cugraph:

Accelerating PyG with NVIDIA cuGraph GNN
----------------------------------------

:pyg:`PyG` can optionally leverage NVIDIA's `cuGraph <https://github.com/rapidsai/cugraph>`_ to accelerate neighbor sampling and achieve better scalability for multi-GPU training on large-scale graphs (2x-8x data loading speedups on billion-edge graphs).

NVIDIA currently recommends the `NVIDIA PyG Container <https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pyg>`_ on NGC as the most reliable way to use cuGraph integration with :pyg:`PyG`. For other installation methods, refer to the `cuGraph GNN repository <https://github.com/rapidsai/cugraph-gnn>`_ and/or the `RAPIDS installation guide <https://docs.rapids.ai/install>`_.

.. note::

   **cuGraph GNN is optional** — all :pyg:`PyG` functionality, including multi-GPU training, works without it. However, for users with NVIDIA GPUs, cuGraph can provide significant speedups and better scalability for neighbor sampling and data loading, especially on large-scale graphs.

`cuGraph <https://github.com/rapidsai/cugraph>`_ is a collection of packages focused on GPU-accelerated graph analytics including support for property graphs and scaling up to thousands of GPUs. cuGraph supports the creation and manipulation of graphs followed by the execution of scalable fast graph algorithms. It is part of the `RAPIDS <https://rapids.ai>`_ accelerated data science framework.

`cuGraph GNN <https://github.com/rapidsai/cugraph-gnn>`_ is a collection of GPU-accelerated plugins that support :pytorch:`PyTorch` and :pyg:`PyG` natively through the *cuGraph-PyG* and *WholeGraph* subprojects. cuGraph GNN is built on top of cuGraph, leveraging its low-level `pylibcugraph <https://github.com/rapidsai/cugraph/tree/branch-25.08/python/pylibcugraph>`_ API and C++ primitives for sampling and other GNN operations (`libcugraph <https://github.com/rapidsai/cugraph/tree/branch-25.08/python/libcugraph>`_). It also includes the :obj:`libwholegraph` and :obj:`pylibwholegraph` libraries for high-performance distributed edgelist and embedding storage. Users have the option of working with these lower-level libraries directly, or through the higher-level API in cuGraph-PyG that directly implements the :class:`~torch_geometric.data.GraphStore`, :class:`~torch_geometric.data.FeatureStore`, :class:`~torch_geometric.loader.NodeLoader`, and :class:`~torch_geometric.loader.LinkLoader` interfaces.

Complete documentation on RAPIDS graph packages, including ``cugraph``, ``cugraph-pyg``, ``pylibwholegraph``, and ``pylibcugraph`` is available on the `RAPIDS docs pages <https://docs.rapids.ai/api/cugraph/nightly/graph_support>`_.

See `rapidsai/cugraph-gnn examples on GitHub <https://github.com/rapidsai/cugraph-gnn/tree/branch-25.12/python/cugraph-pyg/cugraph_pyg/examples>`_ for fully scalable PyG example workflows.

Frequently Asked Questions
--------------------------

#. :obj:`undefined symbol: **make_function_schema**`: This issue signals (1) a **version conflict** between your installed :pytorch:`PyTorch` version and the :obj:`${TORCH}` version specified to install pyg-lib, or (2) a version conflict between the installed CUDA version of :pytorch:`PyTorch` and the :obj:`${CUDA}` version specified to install pyg-lib.
   Please verify that your :pytorch:`PyTorch` version and its CUDA version **match** with your installation command:

   .. code-block:: none

      python -c "import torch; print(torch.__version__)"
      python -c "import torch; print(torch.version.cuda)"
      nvcc --version

   For re-installation, ensure that you do not run into any caching issues by using the :obj:`pip --force-reinstall --no-cache-dir` flags.
   In addition, the :obj:`pip --verbose` option may help to track down any issues during installation.
   If you still do not find any success in installation, please try to install pyg-lib `from source <installation.html#installation-from-source>`__.
