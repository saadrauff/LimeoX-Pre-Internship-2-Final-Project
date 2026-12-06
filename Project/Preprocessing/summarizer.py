
import json
import logging
import random
import re
import time

from google import genai
from google.genai import types


class GeminiSummarizer:

    def __init__(self, config, api_key):

        self.config = config

        self.model = config["model"]

        self.batch_size = int(config["batch_size"])

        self.max_input_chars = int(
            config["max_input_chars_per_article"]
        )

        self.max_output_tokens = int(
            config["max_output_tokens"]
        )

        self.preferred_sentences = int(
            config["preferred_summary_sentences"]
        )

        self.max_sentences = int(
            config["max_summary_sentences"]
        )

        self.max_retries = int(config["max_retries"])

        self.retry_delay = int(
            config["retry_delay_seconds"]
        )

        timeout_ms = int(
            config.get("request_timeout_seconds", 180)
        ) * 1000

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms
            )
        )

        self.logger = logging.getLogger(__name__)

    # --------------------------------------------------
    # PREPARE LONG CONTENT
    # --------------------------------------------------

    def prepare_content(self, content):

        content = str(content or "").strip()

        if len(content) <= self.max_input_chars:
            return content, False

        limit = self.max_input_chars

        # Preserve more of the beginning because news articles
        # commonly introduce their main event in the opening.

        beginning_size = int(limit * 0.75)
        ending_size = limit - beginning_size

        beginning = content[:beginning_size]
        ending = content[-ending_size:]

        prepared = (
            beginning
            + "\n\n[Middle portion omitted due to input length]\n\n"
            + ending
        )

        return prepared, True

    # --------------------------------------------------
    # SENTENCE COUNT
    # --------------------------------------------------

    @staticmethod
    def count_sentences(text):

        text = str(text or "").strip()

        if not text:
            return 0

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text
        )

        return len([
            sentence for sentence in sentences
            if sentence.strip()
        ])

    # --------------------------------------------------
    # VALIDATE SUMMARY
    # --------------------------------------------------

    def clean_summary(self, summary):

        summary = str(summary or "").strip()

        summary = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            summary,
            flags=re.IGNORECASE
        ).strip()

        summary = re.sub(r"\s+", " ", summary)

        if not summary:
            raise ValueError("Empty summary received.")

        sentence_count = self.count_sentences(summary)

        if sentence_count > self.max_sentences:

            sentences = re.split(
                r"(?<=[.!?])\s+",
                summary
            )

            summary = " ".join(
                sentences[:self.max_sentences]
            )

        return summary.strip()

    # --------------------------------------------------
    # BUILD PROMPT
    # --------------------------------------------------

    def build_prompt(self, articles):

        article_data = []

        for article in articles:

            content, was_truncated = self.prepare_content(
                article.get("content", "")
            )

            article_data.append({
                "id": str(article["_row_id"]),

                "title": str(
                    article.get("title", "") or ""
                ),

                "description": str(
                    article.get("description", "") or ""
                ),

                "content": content,

                "content_was_truncated": was_truncated
            })

        prompt = f"""
You are a professional news article summarization system.

Your task is to summarize each news article independently.

PROJECT REQUIREMENTS:

1. Use the article title, description, and content.
2. Identify the central topic and main event.
3. Preserve the most important information.
4. Preserve important people, organizations, locations,
   dates, numbers, figures, and developments when relevant.
5. Do not introduce facts that are not supported by the article.
6. Do not change the original meaning.
7. Avoid unnecessary repetition and irrelevant details.
8. Each summary must be understandable on its own.
9. Prefer approximately {self.preferred_sentences} sentences
   when sufficient, but use more when necessary.
10. Never exceed {self.max_sentences} sentences.
11. Write in clear, professional English.
12. Do not include opinions, assumptions, or additional analysis.
13. Do not mention that the article was summarized.
14. Do not invent missing information.

IMPORTANT:

- The beginning and ending of some long articles may be provided
  with the middle portion omitted.
- Use only the information actually provided.
- Do not assume or reconstruct omitted details.
- Treat every article separately.
- Return one summary for every supplied article ID.

OUTPUT FORMAT:

Return valid JSON only, using this exact structure:

{{
    "summaries": [
        {{
            "id": "article_id",
            "summary": "Generated news summary."
        }}
    ]
}}

ARTICLES:

{json.dumps(article_data, ensure_ascii=False)}
"""

        truncated_count = sum(
            1 for item in article_data
            if item["content_was_truncated"]
        )

        return prompt, truncated_count

    # --------------------------------------------------
    # PARSE JSON RESPONSE
    # --------------------------------------------------

    @staticmethod
    def parse_response(response_text):

        response_text = str(response_text or "").strip()

        response_text = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response_text,
            flags=re.IGNORECASE
        ).strip()

        data = json.loads(response_text)

        if isinstance(data, list):
            summaries = data

        elif isinstance(data, dict):
            summaries = data.get("summaries", [])

        else:
            raise ValueError("Unexpected JSON response format.")

        if not isinstance(summaries, list):
            raise ValueError("Summaries must be a list.")

        results = {}

        for item in summaries:

            if not isinstance(item, dict):
                continue

            article_id = str(item.get("id", "")).strip()

            summary = str(
                item.get("summary", "")
            ).strip()

            if article_id and summary:
                results[article_id] = summary

        return results

    # --------------------------------------------------
    # GEMINI API REQUEST
    # --------------------------------------------------

    def generate_batch(self, articles):

        prompt, truncated_count = self.build_prompt(
            articles
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=float(
                    self.config["temperature"]
                ),
                max_output_tokens=self.max_output_tokens,
                response_mime_type="application/json"
            )
        )

        if not response.text:
            raise ValueError("Gemini returned an empty response.")

        summaries = self.parse_response(response.text)

        expected_ids = {
            str(article["_row_id"])
            for article in articles
        }

        missing_ids = expected_ids - set(summaries.keys())

        if missing_ids:
            raise ValueError(
                f"Gemini omitted {len(missing_ids)} article summaries."
            )

        cleaned_results = {}

        for article_id, summary in summaries.items():

            cleaned_results[article_id] = (
                self.clean_summary(summary)
            )

        return cleaned_results, truncated_count

    # --------------------------------------------------
    # RETRY MECHANISM
    # --------------------------------------------------

    def summarize_batch(self, articles):

        last_error = None

        for attempt in range(1, self.max_retries + 1):

            try:

                return self.generate_batch(articles)

            except Exception as error:

                last_error = error

                self.logger.warning(
                    "Batch request failed. Attempt %s/%s. Error: %s",
                    attempt,
                    self.max_retries,
                    error
                )

                if attempt == self.max_retries:
                    break

                delay = min(
                    self.retry_delay * (2 ** (attempt - 1)),
                    120
                )

                delay += random.uniform(0, 3)

                time.sleep(delay)

        raise RuntimeError(
            f"Batch failed after {self.max_retries} attempts: "
            f"{last_error}"
        )
