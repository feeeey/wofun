"""Momentum model + honest validation.

The model itself is deliberately small -- this is 雅阁's "小的动量追踪模型",
not a research project in architecture. Everything that decides whether this
works lives in the *protocol*, not the estimator:

  features at poll p  ->  execute at poll p+1  ->  exit at poll p+1+H

The one-poll gap between the last observation and the entry price is the whole
point. A model trained to predict the return starting at the same instant it
observes the market is predicting a price it could never have traded at, and it
will look brilliant right up until it loses money.
"""
