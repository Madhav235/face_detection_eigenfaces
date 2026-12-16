const PGM_MIME_TYPES = new Set([
  'image/x-portable-graymap',
  'image/x-pgm',
  'image/pgm',
]);

export function isPgmFile(file) {
  if (!file) return false;
  if (file.type && PGM_MIME_TYPES.has(file.type.toLowerCase())) {
    return true;
  }
  return /\.pgm$/i.test(file.name);
}

function readNextToken(bytes, state) {
  const len = bytes.length;

  while (state.offset < len) {
    const ch = bytes[state.offset];
    // Skip whitespace (space, tab, LF, CR)
    if (ch === 32 || ch === 9 || ch === 10 || ch === 13) {
      state.offset += 1;
      continue;
    }
    // Skip Netpbm comment line starting with '#'
    if (ch === 35) {
      while (state.offset < len && bytes[state.offset] !== 10 && bytes[state.offset] !== 13) {
        state.offset += 1;
      }
      continue;
    }
    break;
  }

  if (state.offset >= len) {
    return null;
  }

  const start = state.offset;
  while (state.offset < len) {
    const ch = bytes[state.offset];
    if (ch === 32 || ch === 9 || ch === 10 || ch === 13 || ch === 35) {
      break;
    }
    state.offset += 1;
  }

  return new TextDecoder('ascii').decode(bytes.subarray(start, state.offset));
}

function parsePgmBuffer(buffer) {
  const bytes = new Uint8Array(buffer);
  const state = { offset: 0 };

  const magic = readNextToken(bytes, state);
  if (magic !== 'P5' && magic !== 'P2') {
    throw new Error('Unsupported PGM format. Expected P5 (binary) or P2 (ASCII).');
  }

  const width = Number(readNextToken(bytes, state));
  const height = Number(readNextToken(bytes, state));
  const maxval = Number(readNextToken(bytes, state));

  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width <= 0 ||
    height <= 0 ||
    !Number.isInteger(maxval) ||
    maxval <= 0 ||
    maxval > 65535
  ) {
    throw new Error('Invalid PGM header dimensions or max pixel value.');
  }

  const pixelCount = width * height;
  const rgba = new Uint8ClampedArray(pixelCount * 4);

  if (magic === 'P5') {
    // Netpbm spec: exactly one whitespace byte separates maxval from raster data.
    if (state.offset >= bytes.length) {
      throw new Error('Unexpected end of PGM file.');
    }
    state.offset += 1;

    const bytesPerSample = maxval < 256 ? 1 : 2;
    if (state.offset + pixelCount * bytesPerSample > bytes.length) {
      throw new Error('PGM file pixel data is truncated.');
    }

    for (let i = 0; i < pixelCount; i += 1) {
      let value;
      if (bytesPerSample === 1) {
        value = bytes[state.offset + i];
      } else {
        const pos = state.offset + i * 2;
        value = (bytes[pos] << 8) | bytes[pos + 1];
      }
      const gray = maxval === 255 ? value : Math.round((value / maxval) * 255);
      const idx = i * 4;
      rgba[idx] = gray;
      rgba[idx + 1] = gray;
      rgba[idx + 2] = gray;
      rgba[idx + 3] = 255;
    }
  } else {
    for (let i = 0; i < pixelCount; i += 1) {
      const token = readNextToken(bytes, state);
      if (token === null) {
        throw new Error('PGM ASCII pixel data is truncated.');
      }
      const value = Number(token);
      if (!Number.isFinite(value)) {
        throw new Error('Invalid pixel value in ASCII PGM file.');
      }
      const gray = maxval === 255 ? value : Math.round((value / maxval) * 255);
      const idx = i * 4;
      rgba[idx] = gray;
      rgba[idx + 1] = gray;
      rgba[idx + 2] = gray;
      rgba[idx + 3] = 255;
    }
  }

  return { width, height, rgba };
}

async function renderPgmToDataUrl(file) {
  const buffer = await file.arrayBuffer();
  const { width, height, rgba } = parsePgmBuffer(buffer);

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;

  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Unable to initialize canvas for PGM preview.');
  }

  const imageData = new ImageData(rgba, width, height);
  ctx.putImageData(imageData, 0, 0);

  return canvas.toDataURL('image/png');
}

/**
 * Generates a browser-renderable preview URL for JPG, JPEG, PNG, and PGM images.
 * @param {File} file
 * @returns {Promise<{ url: string, revoke: () => void }>}
 */
export async function createImagePreview(file) {
  if (isPgmFile(file)) {
    const dataUrl = await renderPgmToDataUrl(file);
    return {
      url: dataUrl,
      revoke: () => {},
    };
  }

  const objectUrl = URL.createObjectURL(file);
  return {
    url: objectUrl,
    revoke: () => URL.revokeObjectURL(objectUrl),
  };
}
