# For stores: webhooks

## Events
We send three events to your server: order.created, installment.paid and order.completed. The body contains the full order.

## Checking the signature
Every request has a Webhook-Signature header. It is an HMAC-SHA256 of the timestamp, a dot and the body, made with your shared secret. Reject requests with a wrong signature or a timestamp older than five minutes.

## Failed deliveries
If your server doesn't answer with a 2xx status, we try again after 2 seconds, then 4, 8 and so on. After 8 failed tries we stop. You can send the event again from the merchant dashboard.

## The same event twice
An event can arrive more than once. Save the Webhook-Id header and ignore ids you have already handled.
