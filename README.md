# 260 Spam Message Detector - AI

A multinomial Naive Bayes spam classifier that is trained in the browser
on a small labelled dataset embedded in script.js. It runs fully offline
and explains every verdict word by word.

## Honest label
This is a local, classical machine-learning demo. It is not a cloud LLM
and not a production spam filter. It learns only from the 64 embedded
messages (32 spam, 32 not spam) plus any examples you add yourself.

Measured result as shipped: on the 16 held-out test messages the model
never trained on, it gets 15 of 16 correct, which is 93.8% accuracy
(precision 88.9%, recall 100%, F1 94.1%). The one mistake is a genuine
"Happy birthday" message flagged as spam. That number is computed live
in the page from the confusion matrix, not typed in. Adding your own
training examples re-measures accuracy on the same untouched test set,
so the displayed number can go up or down. Do not expect 93.8% on
real-world messages: the embedded dataset is small and clean, and real
spam changes wording constantly to evade filters.

## Features
- Live model report: held-out accuracy, precision, recall, F1 and a
  confusion matrix, all recomputed after every retrain
- Classify any message: verdict badge, spam probability bar, and a
  per-word evidence table showing each word's contribution
- Unseen words are listed and honestly reported as ignored
- Add your own labelled examples and retrain; examples persist in
  localStorage and can be removed individually or all at once
- Your examples join training only. The held-out test set is never
  trained on, so the accuracy check stays honest
- Embedded dataset browser with spam / not-spam / train / test filters
- One-click obvious spam and normal message samples
- Classification history saved in localStorage
- Validation: messages under 2 words are rejected
- All user text is escaped before rendering

## How to run
Open index.html in any browser. No server, no network, no build step.
Works from file:// offline.

## Algorithm
Multinomial Naive Bayes with Laplace smoothing:
1. Split: every 4th message of each class is held out for testing
   (8 spam + 8 not spam). The model trains on the other 48 messages.
2. Training counts, per class, how often each word appears. The
   vocabulary as shipped is 306 words.
3. For a new message, each class gets a log score: log class prior plus
   the sum over words of log P(word | class), where
   P(word | class) = (word count in class + 1) / (total class words +
   vocabulary size). The +1 is Laplace smoothing, so a word missing from
   one class does not zero out the whole score.
4. Log scores are converted to a spam probability with the softmax
   function. Probability at or above 50% means spam.
5. Evidence per word = log P(word | spam) - log P(word | not spam),
   multiplied by how many times the word appears.
6. Accuracy, precision, recall and F1 come from running the trained
   model over the 16 held-out messages and counting true positives,
   false positives, true negatives and false negatives.

"Naive" means the model pretends words are independent of each other.
Word order, sender, links and formatting are all ignored.

## Honest limits
- 64 short embedded messages is a teaching dataset, not a real corpus.
  Real filters train on millions of messages and many more signals.
- Bag of words only: "free prize claim now" and a sentence quoting those
  words to warn a friend look the same to this model.
- New slang, spelling tricks (fr33, c@sh) and other languages are unseen
  words and contribute nothing.
- Probabilities from Naive Bayes are famously overconfident. A 99.9%
  spam probability means "very spam-like words", not a calibrated odds.
- Your added examples are stored only in this browser.

Built by MITHAIGHAR TOUFIQ
