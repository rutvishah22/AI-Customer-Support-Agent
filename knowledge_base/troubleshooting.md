# NovaTech AI Tools - Troubleshooting

### 1. API Returns 401 Unauthorized
- **Cause:** Invalid or expired API key.
- **Solution:** Verify that your API key is correctly copied from the Settings panel. If it was compromised, revoke the key and generate a new one. Ensure you are sending the key in the `Authorization: Bearer <TOKEN>` header.

### 2. API Rate Limit Reached (429 Error)
- **Cause:** You have exceeded your daily limit for your current plan (e.g., >500 requests on Basic).
- **Solution:** Upgrade your plan to Pro or Enterprise. If you are already on Enterprise, contact your dedicated account manager.

### 3. Voice Stream Latency is High
- **Cause:** Processing complex multimodal data over standard HTTP.
- **Solution:** Ensure you are using our WebSockets / WebRTC endpoints (`wss://api.novatech.ai/stream`) instead of standard REST callbacks for real-time audio integration.
