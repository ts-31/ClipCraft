// app/page.js
"use client";

import { useState, useRef } from "react";

export default function Page() {
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [highlights, setHighlights] = useState([]);
  const [error, setError] = useState("");
  const inputRef = useRef(null);

  const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "";

  function fmtSecs(s = 0) {
    const mm = Math.floor(s / 60)
      .toString()
      .padStart(2, "0");
    const ss = Math.floor(s % 60)
      .toString()
      .padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function handlePick() {
    inputRef.current?.click();
  }

  function onFileChange(e) {
    setError("");
    const f = e.target.files?.[0] ?? null;
    if (f) setFile(f);
  }

  function reset() {
    setFile(null);
    setHighlights([]);
    setProgress(0);
    setUploading(false);
    setError("");
  }

  async function upload() {
    if (!file) {
      setError("Please pick a video file first.");
      return;
    }

    setError("");
    setUploading(true);
    setProgress(0);
    setHighlights([]);

    try {
      const fd = new FormData();
      fd.append("file", file, file.name);

      const resp = await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", `${API_BASE}/upload`);

        xhr.upload.onprogress = (e) => {
          if (e.lengthComputable) {
            setProgress(Math.round((e.loaded / e.total) * 100));
          }
        };

        xhr.onload = () => {
          try {
            const json = JSON.parse(xhr.responseText);
            if (xhr.status >= 200 && xhr.status < 300) resolve(json);
            else
              reject(new Error(json?.error || `Upload failed (${xhr.status})`));
          } catch (err) {
            reject(err);
          }
        };

        xhr.onerror = () => reject(new Error("Network error during upload"));
        xhr.send(fd);
      });

      const data = resp;
      if (data?.highlights && Array.isArray(data.highlights)) {
        const clips = data.highlights.map((c) => {
          const href = c.file.startsWith("http")
            ? c.file
            : `${API_BASE.replace(/\/$/, "")}/${encodeURI(c.file)}`;
          return { ...c, href };
        });
        setHighlights(clips);
      } else {
        setError("No highlights returned from server.");
      }
    } catch (err) {
      console.error(err);
      setError(err?.message || String(err));
    } finally {
      setUploading(false);
      setProgress(100);
    }
  }

  return (
    <main className="min-h-screen bg-gradient-to-b from-slate-50 to-white flex items-start justify-center p-6">
      <div className="w-full max-w-3xl">
        <div className="bg-white shadow-lg rounded-2xl p-6">
          <h1 className="text-2xl font-semibold mb-1">
            TubeTailor — Quick Highlights
          </h1>
          <p className="text-sm text-slate-500 mb-6">
            Upload a short video (less than 10min). The server will generate
            context-aware 30s highlights.
          </p>

          <div className="flex gap-4 items-center">
            <div
              className="flex-1 border-2 border-dashed border-slate-200 rounded-xl p-4 flex items-center gap-4 cursor-pointer"
              onClick={handlePick}
            >
              <div className="flex-shrink-0 w-20 h-12 bg-slate-100 rounded-md flex items-center justify-center text-slate-400">
                🎬
              </div>
              <div>
                <div className="text-sm font-medium">
                  {file ? file.name : "Click to choose a video or drag & drop"}
                </div>
                <div className="text-xs text-slate-400">
                  {file
                    ? `${(file.size / (1024 * 1024)).toFixed(2)} MB`
                    : "MP4 / MOV / MKV / WEBM"}
                </div>
              </div>
            </div>

            <div className="flex gap-2">
              <button
                onClick={upload}
                disabled={uploading || !file}
                className="px-4 py-2 bg-indigo-600 text-white rounded-lg shadow hover:bg-indigo-700 disabled:opacity-50"
              >
                {uploading ? "Uploading..." : "Upload"}
              </button>
              <button
                onClick={reset}
                className="px-4 py-2 border rounded-lg text-slate-700 hover:bg-slate-50"
              >
                Reset
              </button>
            </div>
          </div>

          <input
            ref={inputRef}
            type="file"
            accept="video/*"
            onChange={onFileChange}
            className="hidden"
          />

          {uploading && (
            <div className="mt-4">
              <div className="text-xs text-slate-500 mb-2">Upload progress</div>
              <div className="w-full bg-slate-100 rounded-full h-3 overflow-hidden">
                <div
                  className="h-3 rounded-full bg-indigo-500 transition-all"
                  style={{ width: `${progress}%` }}
                />
              </div>
            </div>
          )}

          {error && <div className="mt-4 text-sm text-red-600">{error}</div>}

          {highlights.length > 0 && (
            <section className="mt-6">
              <h2 className="text-lg font-medium mb-3">Highlights</h2>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {highlights.map((clip, i) => (
                  <article
                    key={i}
                    className="bg-slate-50 p-3 rounded-xl shadow-sm"
                  >
                    <div className="flex items-start gap-3">
                      <div className="flex-1">
                        <h3 className="font-semibold text-sm">
                          {clip.title || `Highlight ${i + 1}`}
                        </h3>
                        <p className="text-xs text-slate-500">
                          Start: {fmtSecs(clip.start)} • Duration:{" "}
                          {fmtSecs(clip.duration)} • Score:{" "}
                          {clip.score ? Number(clip.score).toFixed(2) : "—"}
                        </p>
                        <div className="mt-3 rounded-md overflow-hidden bg-black/5">
                          <video
                            controls
                            src={clip.href}
                            className="w-full rounded-md bg-black"
                            preload="metadata"
                          />
                        </div>
                      </div>

                      <div className="flex-shrink-0 flex flex-col items-end gap-2 ml-2">
                        <a
                          href={clip.href}
                          download
                          className="text-xs px-3 py-2 bg-white border rounded-lg shadow-sm hover:bg-slate-50"
                        >
                          ⤓ Download
                        </a>
                        <a
                          href={clip.href}
                          target="_blank"
                          rel="noreferrer"
                          className="text-xs px-3 py-2 bg-indigo-600 text-white rounded-lg shadow hover:bg-indigo-700"
                        >
                          ▶ Open
                        </a>
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            </section>
          )}
        </div>

        <footer className="mt-6 text-center text-xs text-slate-400">
          <div>
            Built with Tailwind • Server endpoint:{" "}
            <code>{API_BASE}/upload</code>
          </div>
        </footer>
      </div>
    </main>
  );
}
