from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk import download
download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

class ChatSentimentAnalyzer:
    def __init__(self):
        self.chat_log = []

    def analyze_sentiment(self, message):
        sentiment = sia.polarity_scores(message)
        return sentiment

    def add_message_to_chat_log(self, message):
        self.chat_log.append(message)

    def get_average_sentiment(self):
        total_compound_score = 0
        for message in self.chat_log:
            sentiment = self.analyze_sentiment(message)
            total_compound_score += sentiment['compound']
        average_sentiment = total_compound_score / len(self.chat_log)
        return average_sentiment

    def get_message_sentiment(self, message):
        sentiment = self.analyze_sentiment(message)
        if sentiment['compound'] > 0.05:
            return 'positive'
        elif sentiment['compound'] < -0.05:
            return 'negative'
        else:
            return 'neutral'

    def print_chat_log_sentiments(self):
        for message in self.chat_log:
            sentiment = self.analyze_sentiment(message)
            print(f"Message: {message}, Sentiment: {self.get_message_sentiment(message)}")

analyzer = ChatSentimentAnalyzer()
analyzer.add_message_to_chat_log("I love this product!")
analyzer.add_message_to_chat_log("This product is terrible.")
analyzer.add_message_to_chat_log("It's okay, I guess.")
print(analyzer.get_average_sentiment())
analyzer.print_chat_log_sentiments()

def analyze_user_input(analyzer):
    user_input = input("Enter a message: ")
    analyzer.add_message_to_chat_log(user_input)
    print(f"Sentiment: {analyzer.get_message_sentiment(user_input)}")
    print("Would you like to continue? (yes/no)")
    response = input().lower()
    if response == "yes":
        analyze_user_input(analyzer)
    else:
        analyzer.print_chat_log_sentiments()

analyze_user_input(analyzer)