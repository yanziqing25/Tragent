"""The broker process: the only holder of each paper account's connection.

Run exactly one with: ``python -m tragent.trading.broker``

On one event loop it

* syncs each linked account every 10 seconds: its connection, its balances and positions, and what
  became of its orders (``IbkrAccount``, ``FutuAccount``);
* trades the minute deployments on each completed bar of their symbols (``MinuteFeeds``);
* places and cancels orders as commands arrive from Kafka, and publishes each order that changed
  and each account's balances and positions back to Kafka, for the API to push to the browser.

Every order carries its own ID as a reference the broker keeps, so what a broker lists can be
matched to orders after any restart.

One failure must not stop the rest: each account, order, command and minute decision fails alone
and is logged (``metrics.isolated``).
"""
