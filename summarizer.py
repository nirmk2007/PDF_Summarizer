import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import List, Dict
from google import genai
import time

load_dotenv()

class PDFSummarizer:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

        if not self.api_key:
            raise ValueError("No Gemini API key found. Set GEMINI_API_KEY or GOOGLE_API_KEY in your .env file.")

        self.client = genai.Client(api_key=self.api_key)

        self.summary_prompts = {
            'brief': PromptTemplate(
                input_variables=["text"],
                template="""
Provide a brief, concise summary of the following text in 2-3 sentences.
Focus on the main points and key takeaways.

Text: {text}

Brief Summary:"""
            ),
            'detailed': PromptTemplate(
                input_variables=["text"],
                template="""
Provide a detailed summary of the following text.
Include:
- Main topics and themes
- Key arguments or findings
- Important details and examples
- Conclusions or recommendations

Text: {text}

Detailed Summary:"""
            ),
            'bullet_points': PromptTemplate(
                input_variables=["text"],
                template="""
Summarize the following text as clear, organized bullet points.
Group related information together and use sub-bullets where appropriate.

Text: {text}

Bullet Point Summary:"""
            ),
            'executive': PromptTemplate(
                input_variables=["text"],
                template="""
Create an executive summary of the following text suitable for business leaders.
Include:
- Key insights and findings
- Strategic implications
- Actionable recommendations
- Risk factors or considerations

Text: {text}

Executive Summary:"""
            )
        }

    def _generate_text(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return getattr(response, "text", str(response))

    def summarize_text(self, text: str, summary_type: str = 'detailed') -> str:
        if summary_type not in self.summary_prompts:
            summary_type = 'detailed'

        prompt = self.summary_prompts[summary_type].format(text=text)

        try:
            return self._generate_text(prompt)
        except Exception as e:
            return f"Error generating summary: {str(e)}"

    def summarize_chunks(self, chunks: List[str], summary_type: str = 'detailed') -> Dict:
        chunk_summaries = []

        print(f"Processing {len(chunks)} chunks...")
        for i, chunk in enumerate(chunks):
            print(f"Summarizing chunk {i+1}/{len(chunks)}...")
            try:
                summary = self.summarize_text(chunk, summary_type)
                chunk_summaries.append({
                    'chunk_number': i + 1,
                    'summary': summary,
                    'original_length': len(chunk),
                    'summary_length': len(summary)
                })
                if i < len(chunks) - 1:
                    time.sleep(1)  # rate limit control
            except Exception as e:
                chunk_summaries.append({
                    'chunk_number': i + 1,
                    'summary': f"Error processing chunk: {str(e)}",
                    'original_length': len(chunk),
                    'summary_length': 0
                })

        combined_summary = self.combine_summaries(chunk_summaries, summary_type)

        return {
            'individual_summaries': chunk_summaries,
            'combined_summary': combined_summary,
            'total_chunks': len(chunks),
            'summary_type': summary_type
        }

    def combine_summaries(self, chunk_summaries: List[Dict], summary_type: str) -> str:
        individual_summaries = [cs['summary'] for cs in chunk_summaries if 'Error' not in cs['summary']]
        if not individual_summaries:
            return "No valid summaries were generated."

        combined_text = "\n\n".join([f"Section {i+1}: {summary}" for i, summary in enumerate(individual_summaries)])

        meta_prompt = PromptTemplate(
            input_variables=["summaries", "summary_type"],
            template="""
You have been provided with summaries from different sections of a document.
Create a final, cohesive summary that synthesizes all the information.

Summary Type: {summary_type}

Section Summaries:
{summaries}

Final Cohesive Summary:"""
        )

        try:
            final_prompt = meta_prompt.format(summaries=combined_text, summary_type=summary_type)
            return self._generate_text(final_prompt)
        except Exception as e:
            return f"Combined Summary:\n\n{combined_text}"

    def analyze_document_structure(self, text: str) -> Dict:
        analysis_prompt = PromptTemplate(
            input_variables=["text"],
            template="""
            print("inside analyze_document_structure", text[:100])  # Print the first 100 characters of the text for debugging
Analyze the structure and content of this document. Provide:

1. Document Type (research paper, report, article, etc.)
2. Main Topics/Themes
3. Key Sections or Chapters
4. Target Audience
5. Overall Purpose

Text: {text}

Document Analysis:"""
        )

        try:
            analysis_prompt_text = analysis_prompt.format(text=text[:3000])
            analysis = self._generate_text(analysis_prompt_text)
            return {'analysis': analysis, 'status': 'success'}
        except Exception as e:
            return {'analysis': f"Error analyzing document: {str(e)}", 'status': 'error'}

    def extract_key_quotes(self, text: str) -> List[str]:
        quotes_prompt = PromptTemplate(
            input_variables=["text"],
            template="""
Extract 5-10 key quotes, statements, or important phrases from this text.
Choose quotes that best represent the main ideas or are particularly insightful.

Text: {text}

Key Quotes (one per line):"""
        )

        try:
            quotes_response = self._generate_text(quotes_prompt.format(text=text))
            quotes = [quote.strip() for quote in quotes_response.split('\n') if quote.strip()]
            return quotes[:10]
        except Exception as e:
            return [f"Error extracting quotes: {str(e)}"]