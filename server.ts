import express from 'express';
import http from 'node:http';
import dotenv from 'dotenv';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

interface ScanImageInput {
  mimeType: string;
  data: string;
}

interface NormalizedScanItem {
  clientCode: string;
  clientName: string;
  invoicesCount: number;
  dailyTotal: number;
  collectedAmount: number;
  bag: number;
  carton: number;
  packet: number;
  fridge: number;
  notes: string;
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('مفتاح GEMINI_API_KEY غير مضبوط في إعدادات الخادم.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function normalizeArabicDigits(input: string): string {
  return input
    .replace(/[٠-٩]/g, (d) => String(d.charCodeAt(0) - 0x0660))
    .replace(/[۰-۹]/g, (d) => String(d.charCodeAt(0) - 0x06f0))
    .replace(/٫/g, '.')
    .replace(/٬/g, ',');
}

function parseSafeNumber(val: unknown, fallback = 0): number {
  if (typeof val === 'number') {
    return Number.isFinite(val) ? val : fallback;
  }
  if (typeof val === 'string') {
    const cleaned = normalizeArabicDigits(val).replace(/[^\d.-]/g, '');
    const parsed = parseFloat(cleaned);
    return Number.isFinite(parsed) ? parsed : fallback;
  }
  return fallback;
}

function sanitizeBase64Image(img: ScanImageInput): { mimeType: string; data: string } | null {
  if (!img || typeof img.data !== 'string') return null;
  let mimeType = (img.mimeType || 'image/jpeg').trim().toLowerCase();
  let data = img.data.trim();

  const dataUrlMatch = data.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/s);
  if (dataUrlMatch) {
    mimeType = dataUrlMatch[1].toLowerCase();
    data = dataUrlMatch[2];
  }

  if (!data) return null;
  if (!/^image\/(jpeg|jpg|png|webp|gif|heic|heif)$/i.test(mimeType)) {
    mimeType = 'image/jpeg';
  }
  if (mimeType === 'image/jpg') {
    mimeType = 'image/jpeg';
  }
  return { mimeType, data };
}

function parseJsonSafe(raw: string): unknown {
  const cleaned = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  return JSON.parse(cleaned);
}

function normalizeItemsArray(rawItems: unknown[]): NormalizedScanItem[] {
  const result: NormalizedScanItem[] = [];
  for (const entry of rawItems) {
    if (!entry || typeof entry !== 'object') continue;
    const obj = entry as Record<string, unknown>;
    const clientName = normalizeArabicDigits(String(obj.clientName || '').trim());
    const clientCode = normalizeArabicDigits(String(obj.clientCode || '').trim()) || 'T-NEW';
    const dailyTotal = Math.max(0, parseSafeNumber(obj.dailyTotal, 0));
    const collectedAmount = Math.max(0, parseSafeNumber(obj.collectedAmount, 0));

    if (!clientName && dailyTotal <= 0) continue;

    result.push({
      clientCode,
      clientName: clientName || '---',
      invoicesCount: Math.max(1, Math.round(parseSafeNumber(obj.invoicesCount, 1))),
      dailyTotal,
      collectedAmount,
      bag: Math.max(0, Math.round(parseSafeNumber(obj.bag, 0))),
      carton: Math.max(0, Math.round(parseSafeNumber(obj.carton, 0))),
      packet: Math.max(0, Math.round(parseSafeNumber(obj.packet, 0))),
      fridge: Math.max(0, Math.round(parseSafeNumber(obj.fridge, 0))),
      notes: normalizeArabicDigits(String(obj.notes || '').trim()),
    });
  }
  return result;
}

const OCR_SYSTEM_INSTRUCTION =
  'You are an ultra-fast, high-accuracy Arabic and English OCR engine for pharmaceutical invoice sheets (Tesla Pharma). ' +
  'Extract every visible customer/invoice row and return clean JSON matching the schema. ' +
  'Also provide a clean line-by-line transcription in rawText of the visible words/numbers. ' +
  'Convert Arabic-Indic numerals to standard Western digits in numeric fields. Never invent missing rows.';

const OCR_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    rawText: {
      type: Type.STRING,
      description: 'Clean verbatim OCR text lines extracted from the image(s).',
    },
    items: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          clientCode: { type: Type.STRING },
          clientName: { type: Type.STRING },
          invoicesCount: { type: Type.INTEGER },
          dailyTotal: { type: Type.NUMBER },
          collectedAmount: { type: Type.NUMBER },
          bag: { type: Type.INTEGER },
          carton: { type: Type.INTEGER },
          packet: { type: Type.INTEGER },
          fridge: { type: Type.INTEGER },
          notes: { type: Type.STRING },
        },
        required: ['clientName', 'dailyTotal'],
      },
    },
  },
  required: ['items'],
};

async function withTimeout<T>(promise: Promise<T>, ms: number, timeoutMessage: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<T>((_resolve, reject) => {
        timer = setTimeout(() => reject(new Error(timeoutMessage)), ms);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function isRetryableError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message.toLowerCase() : String(err).toLowerCase();
  return (
    msg.includes('429') ||
    msg.includes('503') ||
    msg.includes('500') ||
    msg.includes('timeout') ||
    msg.includes('network') ||
    msg.includes('econnreset')
  );
}

async function scanBatchWithRetry(
  ai: GoogleGenAI,
  batch: Array<{ mimeType: string; data: string }>,
  attempt = 0
): Promise<{ items: NormalizedScanItem[]; rawText: string }> {
  const parts = [
    ...batch.map((img) => ({
      inlineData: {
        mimeType: img.mimeType,
        data: img.data,
      },
    })),
    {
      text:
        'اقرأ النصوص والأرقام في الصور واستخرج جميع صفوف العملاء والفواتير في items ' +
        '(clientCode, clientName, invoicesCount, dailyTotal, collectedAmount, bag, carton, packet, fridge, notes) ' +
        'واستخرج النص الواضح في rawText بصيغة JSON فقط.',
    },
  ];

  try {
    const response = await withTimeout(
      ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: { parts },
        config: {
          systemInstruction: OCR_SYSTEM_INSTRUCTION,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          responseSchema: OCR_RESPONSE_SCHEMA,
        },
      }),
      28000,
      'انتهت مهلة تحليل الصورة، يرجى إعادة المحاولة بصورة أوضح أو تقليل عدد الصفحات.'
    );

    const text = (response.text ?? '').trim();
    if (!text) return { items: [], rawText: '' };

    const parsed = parseJsonSafe(text);
    if (Array.isArray(parsed)) {
      return { items: normalizeItemsArray(parsed), rawText: '' };
    }
    if (parsed && typeof parsed === 'object') {
      const obj = parsed as { items?: unknown; rawText?: unknown };
      const arr = Array.isArray(obj.items) ? obj.items : [];
      return {
        items: normalizeItemsArray(arr),
        rawText: typeof obj.rawText === 'string' ? obj.rawText.trim() : '',
      };
    }
    return { items: [], rawText: '' };
  } catch (err) {
    if (attempt < 1 && isRetryableError(err)) {
      await new Promise((r) => setTimeout(r, 650 * (attempt + 1)));
      return scanBatchWithRetry(ai, batch, attempt + 1);
    }
    throw err;
  }
}

async function mapWithConcurrency<T, R>(
  list: T[],
  limit: number,
  worker: (item: T, index: number) => Promise<R>
): Promise<R[]> {
  const results = new Array<R>(list.length);
  let nextIdx = 0;

  const runners = Array.from({ length: Math.min(limit, list.length) }, async () => {
    while (nextIdx < list.length) {
      const current = nextIdx++;
      results[current] = await worker(list[current], current);
    }
  });

  await Promise.all(runners);
  return results;
}

function getFriendlyApiError(error: unknown): { status: number; message: string } {
  const rawMsg = error instanceof Error ? error.message : 'تعذر تحليل صور الكشف حالياً.';
  const lower = rawMsg.toLowerCase();

  if (lower.includes('api_key_invalid') || lower.includes('permission_denied') || lower.includes('403')) {
    return {
      status: 403,
      message: 'مفتاح Gemini API غير صالح أو مفقود. يرجى التحقق من Settings > Secrets.',
    };
  }
  if (lower.includes('resource_exhausted') || lower.includes('429')) {
    return {
      status: 429,
      message: 'تم الوصول للحد المؤقت لطلبات القراءة الذكية. انتظر لحظات وأعد المحاولة.',
    };
  }
  return { status: 500, message: rawMsg };
}

async function startServer() {
  const app = express();

  app.use((req, res, next) => {
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
    if (req.method === 'OPTIONS') {
      res.sendStatus(204);
      return;
    }
    next();
  });

  app.use(express.json({ limit: '50mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, service: 'tesla-pharma-rep' });
  });

  app.post('/api/test-ai', async (_req, res) => {
    try {
      const start = Date.now();
      const ai = getGeminiClient();
      const response = await withTimeout(
        ai.models.generateContent({
          model: 'gemini-4-hydrogen',
          contents: 'Reply with OK only.',
          config: {
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          },
        }),
        12000,
        'انتهت مهلة اختبار الاتصال.'
      );
      const latencyMs = Date.now() - start;
      res.json({
        ok: true,
        latencyMs,
        reply: (response.text ?? 'OK').trim(),
      });
    } catch (error) {
      const friendly = getFriendlyApiError(error);
      res.status(friendly.status).json({ ok: false, error: friendly.message });
    }
  });

  app.post('/api/scan-sheets', async (req, res) => {
    const start = Date.now();
    try {
      const body = req.body as { images?: ScanImageInput[] };
      const rawImages = Array.isArray(body?.images) ? body.images : [];
      const images = rawImages
        .map(sanitizeBase64Image)
        .filter((img): img is { mimeType: string; data: string } => img !== null);

      if (images.length === 0) {
        res.status(400).json({ error: 'يرجى إرفاق صورة صالحة واحدة على الأقل للكشف.' });
        return;
      }

      if (images.length > 15) {
        res.status(400).json({ error: 'الحد الأقصى في المرة الواحدة هو 15 صفحة.' });
        return;
      }

      const ai = getGeminiClient();

      // Split multi-page uploads into compact parallel batches for ultra-fast OCR
      const batchSize = images.length <= 4 ? 1 : 2;
      const batches: Array<Array<{ mimeType: string; data: string }>> = [];
      for (let i = 0; i < images.length; i += batchSize) {
        batches.push(images.slice(i, i + batchSize));
      }

      const batchResults = await mapWithConcurrency(batches, 3, (batch) =>
        scanBatchWithRetry(ai, batch)
      );

      const items = batchResults.flatMap((r) => r.items);
      const rawText = batchResults
        .map((r) => r.rawText)
        .filter(Boolean)
        .join('\n---\n');

      res.json({
        items,
        rawText,
        latencyMs: Date.now() - start,
      });
    } catch (error) {
      const friendly = getFriendlyApiError(error);
      res.status(friendly.status).json({ error: friendly.message });
    }
  });

  const httpServer = http.createServer(app);
  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const hmrDisabled = process.env.DISABLE_HMR === 'true';
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        allowedHosts: true,
        ws: { server: httpServer },
        hmr: !hmrDisabled,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`Tesla Pharma Rep server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
