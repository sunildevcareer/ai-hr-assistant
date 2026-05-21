import PyPDF2
import docx
from pathlib import Path
import json
from datetime import datetime
from transformers import pipeline
import requests
from bs4 import BeautifulSoup
import re

class DocumentProcessor:
    def __init__(self):
        self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        self.qa_model = pipeline("question-answering", model="deepset/roberta-base-squad2")
        self.processed_documents = {}
        
    def process_pdf(self, file_path):
        """Extract text from PDF files"""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text() + "\n"
                
                return self._process_extracted_text(text, file_path, "PDF")
        except Exception as e:
            return {"error": f"Failed to process PDF: {str(e)}"}
    
    def process_docx(self, file_path):
        """Extract text from Word documents"""
        try:
            doc = docx.Document(file_path)
            text = ""
            
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            return self._process_extracted_text(text, file_path, "DOCX")
        except Exception as e:
            return {"error": f"Failed to process DOCX: {str(e)}"}
    
    def process_text_file(self, file_path):
        """Process plain text files"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()
            
            return self._process_extracted_text(text, file_path, "TXT")
        except Exception as e:
            return {"error": f"Failed to process text file: {str(e)}"}
    
    def process_url(self, url):
        """Extract and process text from web pages"""
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Extract text
            text = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return self._process_extracted_text(text, url, "WEB")
        except Exception as e:
            return {"error": f"Failed to process URL: {str(e)}"}
    
    def _process_extracted_text(self, text, source, doc_type):
        """Process extracted text and generate insights"""
        if not text.strip():
            return {"error": "No text content found"}
        
        # Clean text
        cleaned_text = self._clean_text(text)
        
        # Generate summary if text is long enough
        summary = ""
        if len(cleaned_text.split()) > 50:
            try:
                # Split long text into chunks for summarization
                chunks = self._split_text_into_chunks(cleaned_text, max_chunk_size=1000)
                summaries = []
                
                for chunk in chunks[:3]:  # Limit to first 3 chunks
                    chunk_summary = self.summarizer(chunk, max_length=130, min_length=30, do_sample=False)
                    summaries.append(chunk_summary[0]['summary_text'])
                
                summary = " ".join(summaries)
            except Exception as e:
                summary = f"Summary generation failed: {str(e)}"
        
        # Extract key information
        key_info = self._extract_key_information(cleaned_text)
        
        # Generate document metadata
        doc_id = f"{doc_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        processed_doc = {
            "document_id": doc_id,
            "source": source,
            "document_type": doc_type,
            "processed_at": datetime.now().isoformat(),
            "text_length": len(cleaned_text),
            "word_count": len(cleaned_text.split()),
            "summary": summary,
            "key_information": key_info,
            "full_text": cleaned_text[:5000],  # Store first 5000 chars
            "status": "processed"
        }
        
        # Store processed document
        self.processed_documents[doc_id] = processed_doc
        
        return processed_doc
    
    def _clean_text(self, text):
        """Clean and normalize text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\?\!\,\;\:\-\(\)]', '', text)
        
        return text.strip()
    
    def _split_text_into_chunks(self, text, max_chunk_size=1000):
        """Split text into manageable chunks"""
        words = text.split()
        chunks = []
        current_chunk = []
        current_size = 0
        
        for word in words:
            if current_size + len(word) > max_chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [word]
                current_size = len(word)
            else:
                current_chunk.append(word)
                current_size += len(word) + 1  # +1 for space
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def _extract_key_information(self, text):
        """Extract key information from text"""
        key_info = {}
        
        # Extract emails
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        if emails:
            key_info['emails'] = list(set(emails))
        
        # Extract phone numbers (simple pattern)
        phone_pattern = r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'
        phones = re.findall(phone_pattern, text)
        if phones:
            key_info['phone_numbers'] = list(set(phones))
        
        # Extract dates (simple pattern)
        date_pattern = r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
        dates = re.findall(date_pattern, text)
        if dates:
            key_info['dates'] = list(set(dates))
        
        # Extract numbers/amounts
        number_pattern = r'\$?\d{1,3}(?:,\d{3})*(?:\.\d{2})?'
        numbers = re.findall(number_pattern, text)
        if numbers:
            key_info['numbers'] = list(set(numbers))
        
        return key_info
    
    def answer_question(self, document_id, question):
        """Answer questions about processed documents"""
        if document_id not in self.processed_documents:
            return {"error": "Document not found"}
        
        document = self.processed_documents[document_id]
        context = document['full_text']
        
        try:
            result = self.qa_model(question=question, context=context)
            return {
                "question": question,
                "answer": result['answer'],
                "confidence": result['score'],
                "document_id": document_id
            }
        except Exception as e:
            return {"error": f"Failed to answer question: {str(e)}"}
    
    def search_documents(self, query):
        """Search through processed documents"""
        results = []
        query_lower = query.lower()
        
        for doc_id, doc in self.processed_documents.items():
            # Simple text search
            if query_lower in doc['full_text'].lower():
                relevance_score = doc['full_text'].lower().count(query_lower)
                results.append({
                    "document_id": doc_id,
                    "source": doc['source'],
                    "document_type": doc['document_type'],
                    "relevance_score": relevance_score,
                    "summary": doc['summary'][:200] + "..." if len(doc['summary']) > 200 else doc['summary']
                })
        
        # Sort by relevance
        results.sort(key=lambda x: x['relevance_score'], reverse=True)
        return results
    
    def get_document_stats(self):
        """Get statistics about processed documents"""
        if not self.processed_documents:
            return {"message": "No documents processed yet"}
        
        total_docs = len(self.processed_documents)
        total_words = sum(doc['word_count'] for doc in self.processed_documents.values())
        doc_types = {}
        
        for doc in self.processed_documents.values():
            doc_type = doc['document_type']
            doc_types[doc_type] = doc_types.get(doc_type, 0) + 1
        
        return {
            "total_documents": total_docs,
            "total_words": total_words,
            "average_words_per_doc": total_words // total_docs if total_docs > 0 else 0,
            "document_types": doc_types,
            "processed_documents": list(self.processed_documents.keys())
        }
    
    def export_processed_data(self, output_file="processed_documents.json"):
        """Export processed documents to JSON"""
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(self.processed_documents, f, indent=2, ensure_ascii=False)
            return f"Data exported to {output_file}"
        except Exception as e:
            return f"Export failed: {str(e)}"