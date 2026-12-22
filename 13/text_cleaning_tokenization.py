# File: text_cleaning_tokenization.py
import re

# Phone keyboards often type a curly apostrophe (’) in contractions.
# The cleaning step aims to preserve meaningful words.
# The function will be reused in later examples.
def clean_and_tokenize(raw_text: str) -> list[str]:
    lowercase_text = raw_text.replace("’", "'").lower()
    clean_text = re.sub(r"[^a-z'\s]", " ", lowercase_text)
    tokens = [word for word in clean_text.split() if len(word) > 1]
    return tokens

customer_review = "My internet has been very slow for 3 days; support didn’t call back!"
tokens = clean_and_tokenize(customer_review)

print(tokens)

# Output:
# ['my', 'internet', 'has', 'been', 'very', 'slow', 'for', 'days', 'support', "didn't", 'call', 'back']
