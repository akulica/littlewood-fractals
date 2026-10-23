// Building and labelling animation keyframes (pure, no DOM): what "Add keyframe" stores for the checked attachments,
// and the marks / tooltip the keyframe list shows for a stored keyframe.
import type { Keyframe } from '../core/animation';
import type { Complex } from '../core/complex';
import type { Camera } from '../core/surface';
import type { ViewRect } from '../core/view';

/** Which optional channels "Add keyframe" attaches (the Attach … checkboxes). */
export interface Attach {
  view: boolean;
  display: boolean;
  camera: boolean;
  surface: boolean;
}

/** The live values a keyframe can capture. */
export interface KeySource {
  coeffs: Complex[];
  view: ViewRect;
  exposure: number;
  gamma: number;
  camera: Camera;
  heightScale: number;
  shading: number;
}

/** A keyframe holding copies of the live values for the attached channels (the coefficients always). */
export function buildKeyframe(src: KeySource, attach: Attach): Keyframe {
  return {
    coeffs: src.coeffs.slice(),
    ...(attach.view && { view: { ...src.view } }),
    ...(attach.display && { exposure: src.exposure, gamma: src.gamma }),
    ...(attach.camera && { camera: { ...src.camera } }),
    ...(attach.surface && { surface: { heightScale: src.heightScale, shading: src.shading } }),
  };
}

/** The emoji marks of the channels a keyframe carries: 📷 view, ◐ exposure/gamma, 🎥 camera, ⛰ height/shading. */
export function keyMarks(key: Keyframe): string {
  return `${key.view ? '📷' : ''}${key.exposure !== undefined ? '◐' : ''}${key.camera ? '🎥' : ''}${key.surface ? '⛰' : ''}`;
}

/** The channels clicking a keyframe shows, for its tooltip. */
export function keyParts(key: Keyframe): string[] {
  return [
    'coefficients',
    ...(key.view ? ['view'] : []),
    ...(key.exposure !== undefined ? ['exposure/gamma'] : []),
    ...(key.camera ? ['camera'] : []),
    ...(key.surface ? ['height/shading'] : []),
  ];
}
