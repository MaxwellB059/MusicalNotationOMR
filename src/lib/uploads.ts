// Which uploads the site accepts. The server decodes any of these with OpenCV (and applies a phone photo's
// rotation tag), so this list only has to match what we promise users.
export const ACCEPT = "image/png,image/jpeg,.png,.jpg,.jpeg";
export const FORMATS_LABEL = "PNG or JPEG";

const TYPES = new Set(["image/png", "image/jpeg", "image/jpg", "image/pjpeg"]);
const EXTENSIONS = /\.(png|jpe?g)$/i;

/** True for PNG and JPEG files. Some browsers leave `type` empty, so the file name is checked too. */
export const isSupportedImage = (file: Pick<File, "name" | "type">): boolean =>
  TYPES.has(file.type.toLowerCase()) || (file.type === "" && EXTENSIONS.test(file.name));
