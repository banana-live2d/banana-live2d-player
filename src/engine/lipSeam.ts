import type { LipSeamConfig } from '../characters/lipSeam.ts';
import type { MouthDetail } from './fineMouth.ts';

function ease(lo: number, hi: number, x: number): number {
  if (!Number.isFinite(x) || !Number.isFinite(lo) || !Number.isFinite(hi) || hi === lo) return 0;
  const t = Math.max(0, Math.min(1, (x - lo) / (hi - lo)));
  return t * t * (3 - 2 * t);
}

// A common normalized domain leaves room for filtering beyond the contour.
// A small change in tracked opening must reveal the gap at the painted line,
// without the open lips jumping to a second center or replacing the nose.
export class LipSeam {
  width = 1;
  height = 1;
  openAlpha = 0;
  closedAlpha = 1;
  teeth = 1;
  private offsetX = 0;
  private offsetY = 0;
  private curve = 0;
  private tilt = 0;
  private thickness = 1;
  private material: WebGLUniformLocation | null = null;
  private paint: WebGLUniformLocation | null = null;
  private tooth: WebGLUniformLocation | null = null;

  prepare(
    m: LipSeamConfig,
    open: number,
    form: number,
    pucker: number,
    funnel: number,
    slide: number,
    fine: MouthDetail
  ): void {
    const openClamped = Number.isFinite(open) ? Math.max(0, Math.min(1, open)) : 0;
    this.openAlpha = ease(0.025, 0.112, openClamped);
    this.closedAlpha = 1 - ease(0.055, 0.146, openClamped);
    const [rx, ry] = m.radii;
    const f = form - m.form;
    const spread = fine.weigh(-0.14, -0.1, 0.065, 0.04);
    const closed =
      m.lineRadius * Math.max(0.49, 1 + 0.232 * f - 0.28 * pucker - 0.12 * funnel + spread);
    const wide = rx * Math.max(0.42, 0.92 + 0.27 * f - 0.27 * funnel - 0.34 * pucker + spread);
    const t = ease(0.015, 0.68, openClamped);
    this.width = closed + (wide - closed) * t * (2 - t);
    const parting = 2.25 * fine.upperUp + 2.4 * fine.lowerDown;
    const h = ry * (1.12 + 0.19 * funnel - 0.16 * pucker);
    this.height =
      (0.61 + (h - 0.61) * openClamped + parting * ease(0, 0.4, openClamped)) * fine.pressed(0.45);
    this.offsetX = slide * 6.7;
    this.offsetY = (this.height - 0.61) * 0.12 + fine.weigh(0, -1.84, -1.66, 1.8);
    // Compress the arc with the corners. A horizontal pucker combined with
    // a frown should not bend the line more steeply as its span disappears.
    const bend = 0.46 + 0.54 * ease(0.4 * m.lineRadius, 1.43 * m.lineRadius, this.width);
    this.curve = (-2.75 * f + 1.18 * pucker + 0.8 * fine.shrug) * fine.pressed(0.47) * bend;
    this.tilt = slide * -1.32;
    this.thickness = fine.pressed(0.42);
    this.teeth = fine.teethAlpha * ease(0.09, 0.34, openClamped);
  }

  place(
    m: LipSeamConfig,
    closed: boolean,
    x: number,
    y: number,
    u: number,
    v: number,
    out: Float32Array | [number, number]
  ): void {
    const dx = x - m.at[0];
    const t = closed ? dx / m.lineRadius : (u - 0.5) * 2.46;
    const arc = (t * t * 1.06) / (1 + 0.1 * t * t);
    const k = closed
      ? (y - m.at[1] - m.slope * dx) * this.thickness
      : (v - 0.5) * 2.62 * this.height;
    out[0] = m.at[0] + this.offsetX + t * this.width;
    out[1] =
      m.at[1] + this.offsetY + m.slope * t * this.width + this.tilt * t + this.curve * arc + k;
  }

  bind(gl: WebGL2RenderingContext, p: WebGLProgram): void {
    this.material = gl.getUniformLocation(p, 'u_lip');
    this.paint = gl.getUniformLocation(p, 'u_lipPaint');
    this.tooth = gl.getUniformLocation(p, 'u_lipTooth');
  }

  use(gl: WebGL2RenderingContext, m: LipSeamConfig, border: boolean): void {
    gl.uniform3f(this.material, this.width, this.height, this.teeth);
    const ink = border ? m.edge : m.shade;
    gl.uniform4f(this.paint, ink[0], ink[1], m.tongue[0], m.tongue[1]);
    gl.uniform2f(this.tooth, m.tooth[0], m.tooth[1]);
  }
}

// Evaluate edge coverage in screen pixels. The two layers use the same
// implicit curve; band width is kept in canvas units even on a narrow vowel.
export const LIP_PAINT = `
uniform vec3 u_lip;
uniform vec4 u_lipPaint;
uniform vec2 u_lipTooth;
vec3 lipColor(vec2 at){
 vec4 pigment=textureLod(u_tex,at,0.);
 return pigment.rgb/max(.001,pigment.a);
}
vec4 lipSurface(vec2 uv,bool border){
 vec2 q=(uv-.5)*vec2(2.46,2.62);
 float x2=q.x*q.x;
 float top=.81*sqrt(1.+.76*x2);
 float radius=q.y<0.?top:1.02;
 float vertical=q.y/radius;
 float d=x2+vertical*vertical-1.;
 float aa=max(.0001,length(vec2(dFdx(d),dFdy(d))));
 float cover=clamp(.5-d/aa,0.,1.);
 vec3 ink=lipColor(u_lipPaint.xy);
 if(!border){
   float shade=1.-.155*clamp(-q.y+.38*x2,0.,1.);
   return vec4(ink*shade,1.)*cover;
 }
 float wire=length(vec2(2.*q.x,2.*vertical/radius)/u_lip.xy);
 float side=smoothstep(.32,.94,abs(q.x));
 float thickness=mix(.66,.21,smoothstep(-.25,.87,q.y))+.45*side;
 thickness=min(thickness,.53*u_lip.y);
 float line=cover-clamp(.5-(d+thickness*wire)/aa,0.,1.);
 float tongueTop=.11+.51*(q.x-.08)*(q.x-.08)+.024*q.x;
 float soft=max(.018,.4*fwidth(q.y));
 float tongue=smoothstep(tongueTop-soft,tongueTop+soft,q.y);
 vec3 blush=lipColor(u_lipPaint.zw);
 float rim=smoothstep(.18,.96,q.y);
 vec3 tongueColor=blush*(.98+.055*rim-.09*x2);
 tongueColor+=vec3(.029,.026,.023)*smoothstep(.12,.56,q.y)*exp(-9.*x2);
 float toothEdge=-.56-.92*q.x*q.x+.04*q.x;
 float tooth=(1.-smoothstep(toothEdge-soft,toothEdge+soft,q.y))*u_lip.z;
 vec3 enamel=lipColor(u_lipTooth)*vec3(.99,.96,.93)*(.91+.09*smoothstep(-.80,-.59,q.y)-.10*x2);
 vec4 fill=vec4(tongueColor,1.)*tongue+vec4(enamel,1.)*tooth;
 float weight=mix(.93,.27,smoothstep(.14,1.,q.y))+.17*side;
 float a=min(1.,weight)*line;
 return vec4(ink*a,a)+fill*cover*(1.-a);
}
`;
