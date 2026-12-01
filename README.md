# Next Word Prediction with LSTM RNN
A mini autofill implementation that lets you predict the next word given certain input data.

## Highlights

Observations made during the project:
- Accuracy started as low as a mere 3%.
- Validation loss increased over epochs, going from 7 to 8 within the first 13 epochs.
- With early stopping implemented, model training stopped at a mere 10% accuracy after 11 epochs, likely due to the increase in validation loss.
- Early stopping was removed to get the following accuracy figures at 50 & 100 epochs respectively: 45%, 89%
- Curiously, this means that the model functions decent on training data (Shakespeare's Hamlet), but poorly on unseen data like modern English.

Streamlit Link (LSTM):
Streamlit Link (GRU):
