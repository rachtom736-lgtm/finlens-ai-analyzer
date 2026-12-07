import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

// Increase body limit for large PDF chunks
app.use(express.json({ limit: "15mb" }));

// Initialize the default server-side Gemini client
const geminiApiKey = process.env.GEMINI_API_KEY || "";
const ai = new GoogleGenAI({
  apiKey: geminiApiKey,
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

// Simple API health check
app.get("/api/health", (req, res) => {
  res.json({ status: "ok", defaultGeminiActive: !!geminiApiKey });
});

// Main analyze endpoint (Streaming)
app.post("/api/analyze", async (req: express.Request, res: express.Response) => {
  const { provider, apiKey, prompt, systemPrompt } = req.body;

  // Set streaming headers
  res.setHeader("Content-Type", "text/plain; charset=utf-8");
  res.setHeader("Transfer-Encoding", "chunked");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");

  try {
    if (provider === "custom-anthropic") {
      if (!apiKey) {
        res.status(400).write("Error: Anthropic API key is required but was not provided.");
        res.end();
        return;
      }

      // Proxy request to Anthropic API
      const response = await fetch("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: {
          "x-api-key": apiKey,
          "anthropic-version": "2023-06-01",
          "content-type": "application/json",
        },
        body: JSON.stringify({
          model: "claude-3-5-sonnet-20241022",
          max_tokens: 4000,
          system: systemPrompt,
          messages: [{ role: "user", content: prompt }],
          stream: true,
        }),
      });

      if (!response.ok) {
        const errorText = await response.text();
        res.write(`Error from Anthropic API: ${errorText}`);
        res.end();
        return;
      }

      const reader = response.body?.getReader();
      if (!reader) {
        res.write("Error: Failed to obtain response stream from Anthropic API.");
        res.end();
        return;
      }

      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          if (trimmed.startsWith("data: ")) {
            const dataStr = trimmed.slice(6);
            if (dataStr === "[DONE]") continue;
            try {
              const parsed = JSON.parse(dataStr);
              if (parsed.type === "content_block_delta" && parsed.delta?.text) {
                res.write(parsed.delta.text);
              }
            } catch (err) {
              // Ignore partial JSON issues in stream chunking
            }
          }
        }
      }
      res.end();
      return;
    } else if (provider === "custom-gemini") {
      if (!apiKey) {
        res.status(400).write("Error: Gemini API key is required but was not provided.");
        res.end();
        return;
      }

      // Initialize a temporary custom client
      const customAi = new GoogleGenAI({
        apiKey: apiKey,
        httpOptions: {
          headers: {
            "User-Agent": "aistudio-build",
          },
        },
      });

      const responseStream = await customAi.models.generateContentStream({
        model: "gemini-3.5-flash",
        contents: prompt,
        config: {
          systemInstruction: systemPrompt,
        },
      });

      for await (const chunk of responseStream) {
        if (chunk.text) {
          res.write(chunk.text);
        }
      }
      res.end();
      return;
    } else {
      // Default: "built-in-gemini"
      if (!geminiApiKey) {
        res.write("Error: Server-side Gemini API key is not configured.");
        res.end();
        return;
      }

      const responseStream = await ai.models.generateContentStream({
        model: "gemini-3.5-flash",
        contents: prompt,
        config: {
          systemInstruction: systemPrompt,
        },
      });

      for await (const chunk of responseStream) {
        if (chunk.text) {
          res.write(chunk.text);
        }
      }
      res.end();
      return;
    }
  } catch (error: any) {
    console.error("Stream generation error:", error);
    res.write(`Error during stream generation: ${error.message || error}`);
    res.end();
  }
});

// Serve frontend with Vite in development, static files in production
async function setupViteOrStatic() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

setupViteOrStatic();
