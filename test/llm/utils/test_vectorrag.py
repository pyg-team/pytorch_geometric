import pytest
import torch

from torch_geometric.llm.utils.vectorrag import DocumentRetriever


@pytest.fixture
def sample_documents():
    """Fixture providing sample documents for testing."""
    return [
        "This is the first test document.",
        "This is the second test document.",
        "This is the third test document.",
    ]


@pytest.fixture
def sample_model():
    """Fixture providing a mock model for testing."""
    from unittest.mock import Mock

    mock_model = Mock()
    # Mock the model to return a simple tensor when called
    mock_model.side_effect = [
        torch.zeros(1, 384),
        torch.ones(1, 384),
        torch.ones(1, 384) * 2,
        torch.ones(1, 384) * 1,
    ]

    return mock_model


def test_save_load(sample_documents, sample_model, tmp_path):
    """Test whether saving/loading a DocumentRetriever maintains state."""
    retriever = DocumentRetriever(sample_documents, model=sample_model)
    retriever.save(tmp_path / "retriever.pth")
    loaded_retriever = DocumentRetriever.load(tmp_path / "retriever.pth",
                                              sample_model)
    assert retriever.raw_docs == loaded_retriever.raw_docs
    assert torch.allclose(retriever.embedded_docs,
                          loaded_retriever.embedded_docs)
    assert retriever.k_for_docs == loaded_retriever.k_for_docs
    assert retriever.model == loaded_retriever.model


def test_query(sample_documents, sample_model):
    """Test query functionality of DocumentRetriever."""
    retriever = DocumentRetriever(sample_documents, model=sample_model)
    query = "What is the first test document?"
    retrieved_docs = retriever.query(query)
    assert retrieved_docs == [sample_documents[0]]


def test_query_after_load_without_model_kwargs(sample_documents, sample_model,
                                               tmp_path):
    """Test querying a loaded DocumentRetriever when model_kwargs is None."""
    retriever = DocumentRetriever(sample_documents, model=sample_model)
    path = tmp_path / "retriever.pth"
    retriever.save(path)

    loaded_retriever = DocumentRetriever.load(path, sample_model)
    retrieved_docs = loaded_retriever.query("What is the first test document?")
    assert retrieved_docs == [sample_documents[0]]


def test_query_with_precomputed_embeddings(sample_documents, sample_model):
    """Test querying when embedded_docs is supplied without model_kwargs."""
    embedded_docs = torch.eye(len(sample_documents))
    retriever = DocumentRetriever(
        sample_documents,
        embedded_docs=embedded_docs,
        k_for_docs=1,
        model=sample_model,
    )
    sample_model.side_effect = None
    sample_model.return_value = torch.tensor([[0.0, 1.0, 0.0]])
    assert retriever.query("second doc") == [sample_documents[1]]


def test_model_kwargs_not_mutated(sample_documents, tmp_path):
    """Test that caller-supplied model_kwargs is not mutated in place."""
    from unittest.mock import Mock

    model = Mock(side_effect=[
        torch.eye(len(sample_documents)),
        torch.tensor([[1.0, 0.0, 0.0]]),
        torch.tensor([[0.0, 1.0, 0.0]]),
    ])
    model_kwargs = {"verbose": True, "batch_size": 2}

    retriever = DocumentRetriever(
        sample_documents,
        k_for_docs=1,
        model=model,
        model_kwargs=model_kwargs,
    )
    assert model_kwargs == {"verbose": True, "batch_size": 2}
    assert model.call_args_list[0].kwargs == {"verbose": True, "batch_size": 2}

    assert retriever.query("first") == [sample_documents[0]]
    assert model.call_args_list[1].kwargs == {"batch_size": 2}

    path = tmp_path / "retriever.pth"
    retriever.save(path)
    loaded = DocumentRetriever.load(path, model=model,
                                    model_kwargs=model_kwargs)
    assert model_kwargs == {"verbose": True, "batch_size": 2}
    assert loaded.query("second") == [sample_documents[1]]
    assert model.call_args_list[2].kwargs == {"batch_size": 2}
