"""
Unit tests for PDF Processor.
"""
import pytest
from unittest.mock import patch, MagicMock
from src.utils.pdf_processor import PDFProcessor, get_pdf_processor


@pytest.fixture
def pdf_processor():
    """Create a PDFProcessor instance for testing."""
    return PDFProcessor()


def test_pdf_processor_initialization(pdf_processor):
    """Test PDFProcessor initialization."""
    assert pdf_processor is not None
    assert pdf_processor.text_splitter is not None


def test_get_pdf_processor():
    """Test get_pdf_processor function."""
    processor = get_pdf_processor()
    assert processor is not None
    assert isinstance(processor, PDFProcessor)


def test_chunk_text(pdf_processor):
    """Test text chunking."""
    text = "This is a test. " * 200  # Create long text
    
    chunks = pdf_processor.chunk_text(text)
    
    assert len(chunks) > 0
    assert all(isinstance(chunk, str) for chunk in chunks)


def test_chunk_text_short(pdf_processor):
    """Test chunking short text."""
    text = "Short text"
    
    chunks = pdf_processor.chunk_text(text)
    
    assert len(chunks) == 1
    assert chunks[0] == text


@patch('src.utils.pdf_processor.PdfReader')
@patch('src.utils.pdf_processor.os.path.exists')
def test_load_pdf(mock_exists, mock_reader, pdf_processor):
    """Test PDF loading."""
    mock_exists.return_value = True
    
    # Mock PDF pages
    mock_page1 = MagicMock()
    mock_page1.extract_text.return_value = "Page 1 content"
    mock_page2 = MagicMock()
    mock_page2.extract_text.return_value = "Page 2 content"
    
    mock_pdf = MagicMock()
    mock_pdf.pages = [mock_page1, mock_page2]
    mock_reader.return_value = mock_pdf
    
    text = pdf_processor.load_pdf("test.pdf")
    
    assert "Page 1 content" in text
    assert "Page 2 content" in text


@patch('src.utils.pdf_processor.os.path.exists')
def test_load_pdf_not_found(mock_exists, pdf_processor):
    """Test loading non-existent PDF."""
    mock_exists.return_value = False
    
    with pytest.raises(FileNotFoundError):
        pdf_processor.load_pdf("nonexistent.pdf")


@patch('src.utils.pdf_processor.PdfReader')
@patch('src.utils.pdf_processor.os.path.exists')
def test_process_pdf(mock_exists, mock_reader, pdf_processor):
    """Test full PDF processing."""
    mock_exists.return_value = True
    
    # Mock PDF
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Test content. " * 100
    mock_pdf = MagicMock()
    mock_pdf.pages = [mock_page]
    mock_reader.return_value = mock_pdf
    
    documents = pdf_processor.process_pdf("test.pdf")
    
    assert len(documents) > 0
    assert all("text" in doc for doc in documents)
    assert all("metadata" in doc for doc in documents)
    assert all("source" in doc["metadata"] for doc in documents)
