{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "8477ce3e-28ef-4749-8936-c4c7087c29eb",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Method 1: Bag of Words (BoW) - CountVectorizer\n",
    "# The Concept:\n",
    "# Imagine you have a bag and you throw all the words from all messages into it. Then you count how many times each word appears in each message.\n",
    "# Example:\n",
    "# Messages:\n",
    "\n",
    "# \"win free money\"\n",
    "# \"free food today\"\n",
    "# \"win the game\"\n",
    "\n",
    "# Step 1: Find all unique words (vocabulary)\n",
    "# → [win, free, money, food, today, the, game]\n",
    "# Step 2: Count occurrences in each message\n",
    "# Message  | win | free | money | food | today | the | game\n",
    "# ---------|-----|------|-------|------|-------|-----|------\n",
    "#    1     |  1  |  1   |   1   |  0   |   0   |  0  |  0\n",
    "#    2     |  0  |  1   |   0   |  1   |   1   |  0  |  0\n",
    "#    3     |  1  |  0   |   0   |  0   |   0   |  1  |  1\n",
    "# Each message is now a vector of numbers! ✅\n",
    "# The Problem with BoW:\n",
    "# Words like \"the\", \"is\", \"a\" appear EVERYWHERE but don't help distinguish spam vs ham. They get high counts but are useless!"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "f00a06bb-867b-49e7-9cba-31d041050d8f",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Method 2: TF-IDF (Better!)\n",
    "# TF-IDF = Term Frequency × Inverse Document Frequency\n",
    "# Sounds scary, but it's simple:\n",
    "# Two parts:\n",
    "# 1. TF (Term Frequency) = How often does a word appear in THIS document?\n",
    "\n",
    "# \"free\" appears 3 times in message → high TF\n",
    "\n",
    "# 2. IDF (Inverse Document Frequency) = How rare is this word across ALL documents?\n",
    "\n",
    "# \"the\" appears in every message → low IDF (common, not useful)\n",
    "# \"prize\" appears in only 2 messages → high IDF (rare, important!)\n",
    "\n",
    "# TF-IDF = TF × IDF\n",
    "# What this does:\n",
    "\n",
    "# Common useless words (\"the\", \"is\") → LOW score (high TF but low IDF)\n",
    "# Important rare words (\"prize\", \"winner\", \"click\") → HIGH score\n",
    "# Spam keywords get highlighted automatically! 🎯\n",
    "\n",
    "\n",
    "# Visual Example:\n",
    "# Let's say we have 100 messages:\n",
    "# WordAppears in message?Appears in how many docs?TF-IDF score\"the\"Yes (3 times)98/100 messagesLOW ⬇️\"free\"Yes (2 times)15/100 messagesMEDIUM ➡️\"prize\"Yes (1 time)3/100 messagesHIGH ⬆️\n",
    "# The model learns: \"prize\" is more important than \"the\" for classification!\n",
    "\n",
    "# Why TF-IDF is Perfect for Spam:\n",
    "# Spam messages have distinctive keywords:\n",
    "\n",
    "# \"free\", \"win\", \"prize\", \"click\", \"urgent\", \"£££\"\n",
    "\n",
    "# TF-IDF automatically gives these words high scores, making it easy for the model to spot spam! 🎯\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "9c5838f8-eefd-428b-82ba-96f60d2e502f",
   "metadata": {},
   "outputs": [],
   "source": [
    "# from sklearn.feature_extraction.text import TfidfVectorizer\n",
    "\n",
    "# messages = [\"win free money\", \"free food today\", \"win the game\"]\n",
    "\n",
    "# # Create the vectorizer\n",
    "# vectorizer = TfidfVectorizer()\n",
    "\n",
    "# # Convert text to numbers\n",
    "# X = vectorizer.fit_transform(messages)\n",
    "\n",
    "# # X is now a matrix of TF-IDF scores!"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
