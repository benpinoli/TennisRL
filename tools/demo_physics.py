"""Print controlled spin and surface comparisons from the reference solver."""
import numpy as np
from tennisrl.physics import Atmosphere, Ball, HARD, CLAY, GRASS, make_state, shot, bounce

def main():
    print("Same launch from x=-8 m, speed 22 m/s horizontally + 5 m/s vertically")
    for rpm in (-2000, 0, 2000):
        result = shot(make_state([-8,0,2],[22,0,5],[0,rpm,0]),1)
        first = result.first
        print(f"spin {rpm:+5d} RPM: {first.event.name}, x={first.state[0]:.3f} m, "
              f"time={first.time:.3f}s, in={result.in_bounds}")
    initial = make_state([-8,0,2],[22,0,5],[0,2000,0])
    impact = shot(initial,1).first.state
    before_speed = np.linalg.norm(initial[3:6])
    impact_speed = np.linalg.norm(impact[3:6])
    vacuum_impact = shot(initial,1,air=Atmosphere(density=0)).first.state
    print(f"Topspin launch to landing: {before_speed:.2f} -> {impact_speed:.2f} m/s "
          f"({100*(1-impact_speed/before_speed):.1f}% lower); "
          f"vacuum impact speed {np.linalg.norm(vacuum_impact[3:6]):.2f} m/s")
    print("\nSame incoming bounce: v=(20,0,-7) m/s, topspin 1200 RPM")
    before = make_state([4,0,Ball().radius],[20,0,-7],[0,1200,0])
    speed = np.linalg.norm(before[3:6])
    for name,surface in (("hard",HARD),("clay",CLAY),("grass",GRASS)):
        after = bounce(before,surface=surface)
        output_speed = np.linalg.norm(after[3:6])
        spin = after[7]*60/(2*np.pi)
        print(f"{name:5s}: {speed:.2f} -> {output_speed:.2f} m/s "
              f"({100*(1-output_speed/speed):.1f}% loss), spin={spin:.0f} RPM")

if __name__ == "__main__":
    main()
