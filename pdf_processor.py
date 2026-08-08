#!/usr/bin/env python3
"""
PDF Processing Script with Japanese Language Support
Ingests PDFs, chunks them using semantic similarity detection with SudachiPy,
and searches for keywords using both exact matching and semantic embeddings.
"""

import os
import re
import hashlib
import unicodedata
import importlib.util
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import warnings
from bisect import bisect_right

import fitz  # PyMuPDF

try:
    import numpy as np
except ImportError:
    np = None

# Optional imports
try:
    from sudachipy import dictionary
    from sudachipy.tokenizer import SplitMode
    SUDACHI_AVAILABLE = True
except ImportError:
    SUDACHI_AVAILABLE = False
    warnings.warn("SudachiPy not available; will fall back to regex sentence splitting")

# Keep the optional semantic dependency lazy: importing this module should not
# initialize PyTorch or a sentence-transformer model.
TRANSFORMERS_AVAILABLE = importlib.util.find_spec("sentence_transformers") is not None


# Keywords to search for
KEYWORDS = [
    # Japanese terms
    "沖縄",
    "沖縄語",
    "沖縄言語",
    "沖縄方言",
    "沖縄諸語",
    "琉球",
    "琉球語",
    "琉球言語",
    "琉球方言",
    "琉球諸語",
    "琉球列島",
    "琉球弧",
    "しまくとぅば",
    "シマクトゥバ",
    "島言葉",
    "島ことば",
    "ウチナーグチ",
    "うちなーぐち",
    "国頭語",
    "Kunigami",
    "宮古語",
    "八重山語",
    "与那国語",
    "奄美語",
    "徳之島語",
    "沖永良部語",
    "喜界島語",

    # Linguistic classification terms
    "日琉語族",
    "琉日語族",
    "Japonic",
    "Ryukyuan languages",
    "Ryukyuan language",
    "Northern Ryukyuan",
    "Southern Ryukyuan",
    "Ryukyuan dialect",
    "Ryukyuan dialects",
    "Okinawan language",
    "Okinawan languages",
    "Okinawan dialect",
    "Okinawan dialects",

    # English academic terminology
    "Ryukyu",
    "Luchuan",
    "Shimakutuba",
    "Uchinaaguchi",
    "Uchinaguchi",
    "Amami language",
    "Miyako language",
    "Yaeyama language",
    "Yonaguni language",
    "Kunigami language",

    # Classification discourse
    "language shift",
    "language endangerment",
    "endangered language",
    "endangered languages",
    "minority language",
    "heritage language",
    "indigenous language",
    "dialect continuum",
    "language ideology",
    "language policy",
    "language revitalization",
    "linguistic assimilation",

    # Japanese discourse terminology
    "少数言語",
    "危機言語",
    "消滅危機言語",
    "継承語",
    "先住民言語",
    "言語復興",
    "言語 revitalization",
    "言語政策",
    "同化政策",
    "方言札",
    "標準語教育",
    "日本語同化",
    "方言か言語か",
    "琉球語派",
    "琉球語群",
]


def normalize_with_offsets(text: str) -> Tuple[str, List[int]]:
    """NFKC-normalize text while retaining an index for every normalized char."""
    normalized_parts = []
    offset_map = []
    for index, char in enumerate(text):
        normalized = unicodedata.normalize("NFKC", char)
        normalized_parts.append(normalized)
        offset_map.extend([index] * len(normalized))
    return "".join(normalized_parts), offset_map


def discover_pdf_files(directory: str | Path = ".") -> List[Path]:
    """Return recursive, deterministic, case-insensitive, duplicate-free PDF paths."""
    root = Path(directory)
    found = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.casefold() == ".pdf":
            resolved = path.resolve()
            found.setdefault(str(resolved).casefold(), resolved)
    return sorted(found.values(), key=lambda path: str(path).casefold())


def report_path_for_pdf(pdf_path: str | Path, output_dir: str | Path = "reports") -> Path:
    """Build a collision-resistant report path, including the source identity."""
    source = Path(pdf_path).resolve()
    digest = hashlib.sha256(str(source).casefold().encode("utf-8")).hexdigest()[:12]
    return Path(output_dir) / f"{source.stem}_{digest}_report.txt"


class SemanticChunker:
    """
    Chunks Japanese/English text by detecting topic shifts via embedding similarity.
    Uses SudachiPy for sentence segmentation and sentence-transformers for embeddings.
    """
    
    def __init__(self,
                 model,
                 breakpoint_threshold: float = 0.3,
                 min_sentences_per_chunk: int = 3,
                 max_sentences_per_chunk: int = 30):
        """
        Initialize the chunker.
        
        Args:
            model: A loaded SentenceTransformer instance.
            breakpoint_threshold: Similarity threshold below which a breakpoint occurs.
            min_sentences_per_chunk: Merge segments with fewer sentences.
            max_sentences_per_chunk: Force breakpoint when this many sentences is reached.
        """
        self.model = model
        self.breakpoint_threshold = breakpoint_threshold
        self.min_sentences_per_chunk = min_sentences_per_chunk
        self.max_sentences_per_chunk = max_sentences_per_chunk
        
        # Initialize SudachiPy tokenizer
        if SUDACHI_AVAILABLE:
            try:
                self.tokenizer = dictionary.Dictionary().create()
            except Exception as e:
                warnings.warn(f"Failed to initialize SudachiPy: {e}; will use regex fallback")
                self.tokenizer = None
        else:
            self.tokenizer = None
    
    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using SudachiPy or regex fallback.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences including terminal punctuation
        """
        if self.tokenizer is not None:
            try:
                tokens = self.tokenizer.tokenize(text, SplitMode.C)
                sentences = []
                current_sentence = ""
                
                for token in tokens:
                    surface = token.surface()
                    current_sentence += surface
                    
                    # Check for sentence-terminal punctuation
                    if surface in {"。", "！", "？", "\n"}:
                        sentences.append(current_sentence)
                        current_sentence = ""
                
                # Add any remaining text
                if current_sentence.strip():
                    sentences.append(current_sentence)
                
                return [s for s in sentences if s.strip()]
            except Exception as e:
                warnings.warn(f"SudachiPy tokenization failed: {e}; falling back to regex")
        
        # Regex fallback
        sentences = re.split(r'(?<=[。！？\n])', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def chunk(self, text: str, page_map: List[Tuple[int, int]]) -> List[Dict]:
        """
        Split text into chunks by detecting semantic breakpoints.
        
        Args:
            text: Input text
            page_map: List of (start_char, end_char) tuples for each page
            
        Returns:
            List of chunk dicts with keys: text, start_char, end_char, page_start, page_end, embedding
        """
        sentences = self._split_sentences(text)
        
        if not sentences:
            return []
        
        # If fewer sentences than minimum, return as single chunk
        if len(sentences) < self.min_sentences_per_chunk:
            chunk_text = "".join(sentences)
            embedding = self.model.encode(chunk_text, normalize_embeddings=True)
            page_start = self._page_for_offset(0, page_map)
            page_end = self._page_for_offset(len(chunk_text) - 1, page_map)
            return [{
                "text": chunk_text,
                "start_char": 0,
                "end_char": len(chunk_text),
                "page_start": page_start,
                "page_end": page_end,
                "embedding": embedding.astype(np.float32)
            }]
        
        # Encode all sentences
        sentence_embeddings = self.model.encode(
            sentences,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False
        )
        
        # Compute similarities between adjacent sentences
        similarities = []
        for i in range(len(sentence_embeddings) - 1):
            # Dot product (embeddings are normalized)
            sim = float(np.dot(sentence_embeddings[i], sentence_embeddings[i + 1]))
            if np.isnan(sim):
                warnings.warn(f"NaN similarity at sentence {i}; treating as 0.0")
                sim = 0.0
            similarities.append(sim)
        
        # Identify breakpoints
        breakpoints = [0]  # Always start with first sentence
        sentence_count = 1
        
        for i, sim in enumerate(similarities):
            sentence_count += 1
            
            # Breakpoint if below threshold or if max_sentences reached
            if sim < self.breakpoint_threshold or sentence_count >= self.max_sentences_per_chunk:
                breakpoints.append(i + 1)
                sentence_count = 1
        
        if breakpoints[-1] != len(sentences):
            breakpoints.append(len(sentences))
        
        # Merge small segments
        merged_breakpoints = [0]
        for i in range(1, len(breakpoints)):
            segment_size = breakpoints[i] - breakpoints[i - 1]
            if segment_size < self.min_sentences_per_chunk and i < len(breakpoints) - 1:
                # Don't add this breakpoint; merge with next
                continue
            merged_breakpoints.append(breakpoints[i])
        
        if merged_breakpoints[-1] != len(sentences):
            merged_breakpoints.append(len(sentences))
        
        # Build chunks
        chunks = []
        sentence_offset = 0
        
        for i in range(len(merged_breakpoints) - 1):
            start_idx = merged_breakpoints[i]
            end_idx = merged_breakpoints[i + 1]
            
            chunk_sentences = sentences[start_idx:end_idx]
            chunk_text = "".join(chunk_sentences)
            
            # Find character offsets
            char_offset = sum(len(s) for s in sentences[:start_idx])
            start_char = char_offset
            end_char = char_offset + len(chunk_text)
            
            # Compute mean embedding for the chunk
            chunk_embedding_indices = list(range(start_idx, end_idx))
            if chunk_embedding_indices:
                mean_embedding = sentence_embeddings[chunk_embedding_indices].mean(axis=0)
                # Normalize
                norm = np.linalg.norm(mean_embedding)
                if norm > 0:
                    mean_embedding = mean_embedding / norm
            else:
                mean_embedding = np.zeros(sentence_embeddings.shape[1])
            
            # Look up page numbers
            page_start = self._page_for_offset(start_char, page_map)
            page_end = self._page_for_offset(end_char - 1, page_map) if end_char > 0 else page_start
            
            chunks.append({
                "text": chunk_text,
                "start_char": start_char,
                "end_char": end_char,
                "page_start": page_start,
                "page_end": page_end,
                "embedding": mean_embedding.astype(np.float32)
            })
        
        return chunks
    
    def _page_for_offset(self, offset: int, page_map: List[Tuple[int, int]]) -> Optional[int]:
        """
        Find the 1-based page number for a character offset using binary search.
        
        Args:
            offset: Character offset in text
            page_map: List of (start_char, end_char) for each page
            
        Returns:
            1-based page number, or None if offset is out of range
        """
        if not page_map:
            return None
        
        # Binary search for the page
        starts = [p[0] for p in page_map]
        page_idx = bisect_right(starts, offset) - 1
        
        if page_idx < 0 or page_idx >= len(page_map):
            return None
        
        return page_idx + 1  # Convert to 1-based



class PDFProcessor:
    """Process PDF files and extract text."""
    
    @staticmethod
    def extract_text_from_pdf(pdf_path: str) -> Tuple[str, List[Tuple[int, int]]]:
        """
        Extract and normalize text from a PDF file.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Tuple of (normalized_text, page_map) where page_map contains
            (start_char, end_char) for each page in the normalized text
        """
        pages = []
        try:
            doc = fitz.open(pdf_path)
            for page_num, page in enumerate(doc):
                page_text = page.get_text()
                pages.append(page_text)
            doc.close()
        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
            return "", []
        
        if not pages:
            return "", []
        
        # Normalize and join pages
        normalized_pages = []
        for page_text in pages:
            # Apply NFKC normalization
            normalized = unicodedata.normalize("NFKC", page_text)
            # Collapse multiple spaces/ideographic spaces to single space, preserve newlines
            normalized = re.sub(r'[ \u3000]+', ' ', normalized)
            # Collapse 3+ consecutive newlines to 2
            normalized = re.sub(r'\n{3,}', '\n\n', normalized)
            normalized_pages.append(normalized)
        
        # Join with double newline separator (not "--- Page N ---")
        full_text = "\n\n".join(normalized_pages)
        
        # Build page map
        page_map = []
        offset = 0
        for page_text in normalized_pages:
            start_char = offset
            end_char = offset + len(page_text)
            page_map.append((start_char, end_char))
            offset = end_char + 2  # Account for "\n\n" separator
        
        return full_text, page_map
    
    @staticmethod
    def page_for_offset(offset: int, page_map: List[Tuple[int, int]]) -> Optional[int]:
        """
        Find the 1-based page number for a character offset using binary search.
        
        Args:
            offset: Character offset in text
            page_map: List of (start_char, end_char) for each page
            
        Returns:
            1-based page number, or None if offset is out of range
        """
        if not page_map:
            return None
        
        # Binary search for the page
        starts = [p[0] for p in page_map]
        page_idx = bisect_right(starts, offset) - 1
        
        if page_idx < 0 or page_idx >= len(page_map):
            return None
        
        return page_idx + 1  # Convert to 1-based


class KeywordSearcher:
    """Search for keywords in chunked text with exact matching."""
    
    def __init__(self, keywords: List[str]):
        """
        Initialize with keywords to search for.
        
        Args:
            keywords: List of keywords (case-sensitive for Japanese)
        """
        self.keywords = keywords
    
    def search(self, chunks: List[Dict[str, any]]) -> List[Dict]:
        """
        Search for keywords in chunks using exact matching.
        
        Args:
            chunks: List of text chunks with page information
            
        Returns:
            List of matches with context, deduplicated by (keyword, absolute_position)
        """
        matches = []
        seen_positions = set()
        
        for chunk_idx, chunk in enumerate(chunks):
            text = chunk["text"]
            normalized_text, offset_map = normalize_with_offsets(text)
            
            for keyword in self.keywords:
                # Normalize keyword
                keyword_normalized = unicodedata.normalize("NFKC", keyword)
                
                # Case-insensitive search for English, case-sensitive for Japanese
                if any(ord(c) > 127 for c in keyword_normalized):
                    # Japanese keyword
                    positions = [
                        m.start() for m in re.finditer(re.escape(keyword_normalized), normalized_text)
                    ]
                else:
                    # English keyword
                    positions = [
                        m.start()
                        for m in re.finditer(re.escape(keyword_normalized), normalized_text, re.IGNORECASE)
                    ]
                
                for pos in positions:
                    original_pos = offset_map[pos] if pos < len(offset_map) else len(text)
                    absolute_pos = chunk.get("start_char", 0) + original_pos
                    
                    # Deduplicate by (keyword, absolute_position)
                    dedup_key = (keyword_normalized, absolute_pos)
                    if dedup_key in seen_positions:
                        continue
                    seen_positions.add(dedup_key)
                    
                    # Extract context around the match (300 chars before and after)
                    context_start = max(0, original_pos - 300)
                    context_end = min(len(text), original_pos + len(keyword_normalized) + 300)
                    context = text[context_start:context_end]
                    
                    page_start = chunk.get("page_start")
                    page_end = chunk.get("page_end", page_start)
                    
                    matches.append({
                        "keyword": keyword_normalized,
                        "chunk_index": chunk_idx,
                        "position": pos,
                        "context": context,
                        "absolute_position": absolute_pos,
                        "page_start": page_start,
                        "page_end": page_end,
                        "match_type": "exact",
                        "score": 1.0
                    })
        
        return matches


class SemanticSearcher:
    """
    Searches chunks using multilingual embeddings.
    Reuses chunk embeddings already computed by SemanticChunker.
    """
    
    def __init__(self, keywords: List[str], model):
        """
        Initialize with keywords and a pre-loaded SentenceTransformer model.
        
        Args:
            keywords: List of keywords to search for
            model: A loaded SentenceTransformer instance
        """
        self.keywords = keywords
        self.model = model
        
        # Normalize and encode keywords with "query: " prefix (required by E5 models)
        normalized_keywords = [unicodedata.normalize("NFKC", kw) for kw in keywords]
        query_keywords = [f"query: {kw}" for kw in normalized_keywords]
        
        self.keyword_embeddings = self.model.encode(
            query_keywords,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False
        )
        self.normalized_keywords = normalized_keywords
    
    def search(self, chunks: List[Dict], threshold: float = 0.72) -> List[Dict]:
        """
        Search chunks using semantic similarity.
        
        Args:
            chunks: List of text chunks with embeddings
            threshold: Minimum similarity score (0.0-1.0)
            
        Returns:
            List of semantic matches sorted by score descending
        """
        matches = []
        
        # Collect chunk embeddings, skip chunks without embeddings
        chunk_embeddings_list = []
        valid_chunk_indices = []
        
        for idx, chunk in enumerate(chunks):
            if "embedding" in chunk and chunk["embedding"] is not None:
                chunk_embeddings_list.append(chunk["embedding"])
                valid_chunk_indices.append(idx)
        
        if not chunk_embeddings_list:
            return []  # No chunks with embeddings
        
        # Stack embeddings into a matrix [n_chunks, embedding_dim]
        chunk_embeddings = np.vstack(chunk_embeddings_list)
        
        # Compute similarity: [n_keywords, n_chunks]
        scores = self.keyword_embeddings @ chunk_embeddings.T
        
        # Emit matches above threshold
        for kw_idx, keyword in enumerate(self.normalized_keywords):
            for local_chunk_idx, chunk_score in enumerate(scores[kw_idx]):
                if chunk_score >= threshold:
                    chunk_idx = valid_chunk_indices[local_chunk_idx]
                    chunk = chunks[chunk_idx]
                    
                    page_start = chunk.get("page_start")
                    page_end = chunk.get("page_end", page_start)
                    context = chunk.get("text", "")[:300]
                    
                    matches.append({
                        "keyword": keyword,
                        "chunk_index": chunk_idx,
                        "score": float(chunk_score),
                        "match_type": "semantic",
                        "absolute_position": chunk.get("start_char", 0),
                        "page_start": page_start,
                        "page_end": page_end,
                        "context": context
                    })
        
        # Sort by score descending
        matches.sort(key=lambda m: m["score"], reverse=True)
        return matches


def merge_and_rank(
    exact_matches: List[Dict],
    semantic_matches: List[Dict],
    exact_weight: float = 1.0,
    semantic_weight: float = 0.85
) -> List[Dict]:
    """
    Merge exact and semantic matches, rank by score, deduplicate.
    
    Args:
        exact_matches: List of exact match dicts
        semantic_matches: List of semantic match dicts
        exact_weight: Score multiplier for exact matches
        semantic_weight: Score multiplier for semantic matches
        
    Returns:
        Merged, ranked list of matches
    """
    # Assign scores
    for match in exact_matches:
        match["score"] = exact_weight
    
    for match in semantic_matches:
        match["score"] = match.get("score", 0.5) * semantic_weight
    
    # Concatenate
    all_matches = exact_matches + semantic_matches
    
    # Deduplicate by (keyword, chunk_index): keep exact if both present
    seen = {}
    for match in all_matches:
        key = (match["keyword"], match["chunk_index"])
        if key not in seen:
            seen[key] = match
        elif match["match_type"] == "exact":
            # Prefer exact over semantic
            seen[key] = match
    
    # Convert back to list
    merged = list(seen.values())
    
    # Sort by score descending, then by keyword
    merged.sort(key=lambda m: (-m["score"], m["keyword"]))
    
    return merged


def process_pdf(pdf_path: str, output_dir: str = "reports") -> str:
    """
    Process a single PDF file using exact keyword matching only.
    
    Args:
        pdf_path: Path to PDF file
        output_dir: Directory to save reports
        
    Returns:
        Report summary
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nProcessing: {pdf_path}")
    
    # Extract text from PDF
    pdf_processor = PDFProcessor()
    text, page_map = pdf_processor.extract_text_from_pdf(pdf_path)
    
    if not text.strip():
        print(f"Warning: No text extracted from {pdf_path}")
        return ""
    
    print(f"Extracted {len(text)} characters")
    
    # Create simple chunks without semantic analysis
    chunks = []
    chunk_size = 5000
    for i in range(0, len(text), chunk_size):
        chunk_text = text[i:i + chunk_size]
        start_char = i
        end_char = min(i + chunk_size, len(text))
        
        page_start = PDFProcessor.page_for_offset(start_char, page_map)
        page_end = PDFProcessor.page_for_offset(end_char - 1, page_map) if end_char > 0 else page_start
        
        chunks.append({
            "text": chunk_text,
            "start_char": start_char,
            "end_char": end_char,
            "page_start": page_start,
            "page_end": page_end,
        })
    
    print(f"Created {len(chunks)} chunks")
    
    # Search for keywords using exact matching only
    exact_matches = KeywordSearcher(KEYWORDS).search(chunks)
    print(f"Found {len(exact_matches)} exact matches")
    
    # Generate report
    report_path = report_path_for_pdf(pdf_path, output_dir)
    generate_report(pdf_path, exact_matches, str(report_path))
    
    return report_path


def generate_report(pdf_path: str, matches: List[Dict], report_path: str):
    """
    Generate a report file with keyword mentions.
    
    Args:
        pdf_path: Source PDF path
        matches: List of keyword matches
        report_path: Output report path
    """
    with open(report_path, 'w', encoding='utf-8') as f:
        exact_count = sum(1 for match in matches if match.get("match_type") == "exact")
        semantic_count = sum(1 for match in matches if match.get("match_type") == "semantic")
        total_unique = len(matches)
        
        f.write(f"PDF Analysis Report\n")
        f.write(f"{'=' * 80}\n")
        f.write(f"Source PDF: {pdf_path}\n")
        f.write(f"Exact matches: {exact_count}  |  Semantic matches: {semantic_count}  |  Total unique: {total_unique}\n")
        f.write(f"{'=' * 80}\n\n")
        
        if not matches:
            f.write("No keywords found in this PDF.\n")
            return
        
        # Group matches by keyword
        matches_by_keyword = {}
        for match in matches:
            keyword = match["keyword"]
            if keyword not in matches_by_keyword:
                matches_by_keyword[keyword] = []
            matches_by_keyword[keyword].append(match)
        
        # Write summary
        f.write("Summary by Keyword:\n")
        f.write("-" * 80 + "\n")
        for keyword in sorted(matches_by_keyword.keys()):
            count = len(matches_by_keyword[keyword])
            f.write(f"{keyword}: {count} mention(s)\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("Detailed Mentions:\n")
        f.write("=" * 80 + "\n\n")
        
        # Write detailed matches
        for keyword in sorted(matches_by_keyword.keys()):
            f.write(f"\n{keyword}\n")
            f.write("-" * 80 + "\n")
            
            for i, match in enumerate(matches_by_keyword[keyword], 1):
                page_start = match.get("page_start")
                page_end = match.get("page_end")
                if page_start is None:
                    page_info = "Page: N/A"
                elif page_end is None or page_end == page_start:
                    page_info = f"Page: {page_start}"
                else:
                    page_info = f"Pages: {page_start}-{page_end}"
                
                f.write(f"\nMention {i}:\n")
                f.write(f"  Match type: {match.get('match_type')}\n")
                f.write(f"  Score: {match.get('score', 0.0):.3f}\n")
                f.write(f"  Chunk: {match['chunk_index']}\n")
                f.write(f"  {page_info}\n")
                f.write(f"  Position in document: {match['absolute_position']}\n")
                f.write(f"  Context:\n")
                f.write(f"  {repr(match['context'])}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("Report generated successfully.\n")
    
    print(f"Report saved to: {report_path}")


def main():
    """Main entry point."""
    print("Searching for keywords in PDFs using exact matching...")
    
    # Find all PDFs in the current directory
    pdf_files = discover_pdf_files(Path("."))
    
    if not pdf_files:
        print("No PDF files found in the current directory.")
        print("Please add PDF files and run this script again.")
        return
    
    print(f"Found {len(pdf_files)} PDF file(s)")
    
    # Process each PDF
    for pdf_file in pdf_files:
        try:
            process_pdf(str(pdf_file))
        except Exception as e:
            print(f"Error processing {pdf_file}: {e}")


if __name__ == "__main__":
    main()
