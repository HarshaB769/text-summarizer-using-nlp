from transformers import pipeline

class TextSummarizer:
    def __init__(self, model_name="facebook/bart-large-cnn"): # Changed default model to BART
        """
        Initializes the summarizer with a pre-trained model.
        "t5-small", "t5-base", "facebook/bart-large-cnn" are good options.
        """
        try:
            # BART models often work well for concise summaries, especially
            # the one fine-tuned on CNN/Daily Mail.
            self.summarizer_pipeline = pipeline("summarization", model=model_name)
            print(f"Successfully loaded summarization model: {model_name}")
        except Exception as e:
            print(f"Error loading model {model_name}: {e}")
            self.summarizer_pipeline = None

    def summarize_text(self, text, min_length=30, max_length=150):
        """
        Generates an abstractive summary of the given text.
        """
        if not self.summarizer_pipeline:
            return "Summarization model not loaded. Please check the model name or your internet connection."

        if not text.strip():
            return "Please provide some text to summarize."

        # Input truncation for very long documents (BART's context window is also limited, typically 1024 tokens)
        if len(text.split()) > 700: # Adjust threshold based on model's max input tokens
            text = " ".join(text.split()[:700]) # Truncate to first 700 words

        try:
            summary = self.summarizer_pipeline(
                text,
                min_length=min_length,
                max_length=max_length,
                do_sample=False, # For deterministic output
                truncation=True # Explicitly truncate input if too long for the model
            )
            return summary[0]['summary_text']
        except Exception as e:
            return f"An error occurred during summarization: {e}"

# Example usage (for testing purposes) - you can keep this or remove it
if __name__ == "__main__":
    summarizer = TextSummarizer()
    long_text = """
    Artificial intelligence (AI) is a wide-ranging branch of computer science concerned with building smart machines capable of performing tasks that typically require human intelligence. AI is an interdisciplinary science with multiple approaches, but advancements in machine learning and deep learning are creating a paradigm shift in virtually every sector of the tech industry. It has become the driving force behind innovative technologies like self-driving cars, advanced medical diagnostics, sophisticated financial trading algorithms, and personalized recommendation systems. The field of AI is continually evolving, pushing the boundaries of what machines can achieve and how they interact with the world, leading to profound societal and economic impacts. Researchers are actively working on ethical AI frameworks to ensure responsible development and deployment of these powerful technologies.
    """
    print("Original Text Length:", len(long_text.split()), "words")
    summary = summarizer.summarize_text(long_text, min_length=20, max_length=50) # More aggressive settings
    print("Generated Summary (BART, aggressive settings):")
    print(summary)
    print("Summary Length:", len(summary.split()), "words")