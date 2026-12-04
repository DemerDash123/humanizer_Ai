import { FileUp } from "lucide-react";
import { useRef, useState } from "react";

const ACCEPT = ".pdf,.docx,.doc,.txt,.md,.rtf,.odt,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp";

export default function Dropzone({ onFiles, multiple = true, disabled }: { onFiles: (f: File[]) => void; multiple?: boolean; disabled?: boolean }) {
  const [over, setOver] = useState(false);
  const ref = useRef<HTMLInputElement>(null);
  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); if (!disabled) onFiles(Array.from(e.dataTransfer.files)); }}
      className={`flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition ${
        over ? "border-brand-500 bg-brand-50 dark:bg-brand-500/10" : "border-slate-300 dark:border-slate-700"}`}>
      <FileUp className="mb-3 h-8 w-8 text-brand-600" aria-hidden />
      <p className="font-medium">Drag and drop {multiple ? "files" : "a file"} here</p>
      <p className="mt-1 text-xs text-slate-500">PDF, Word (.docx, .doc), RTF, ODT, TXT, Markdown, or images/scans (OCR) · up to 25 MB each</p>
      <button type="button" className="btn-outline mt-4" disabled={disabled} onClick={() => ref.current?.click()}>Choose {multiple ? "files" : "file"}</button>
      <input ref={ref} type="file" className="sr-only" accept={ACCEPT} multiple={multiple} aria-label="Choose files to upload"
        onChange={(e) => { const f = Array.from(e.target.files ?? []); e.target.value = ""; if (f.length) onFiles(f); }} />
    </div>
  );
}
