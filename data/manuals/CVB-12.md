# CVB-12 Control Valve Block 12-station · Service manual

*Fictional manual written for this portfolio project. Vellmar Hydraulics does not exist.*

## p. 22 · CVB-V01 · A station does not switch
**Symptoms:** one valve station does not switch, the actuator on that station does not move, one head or axis out of service.
**Likely causes:** burnt solenoid coil; missing control signal; spool stuck by contamination.
**Checks:**
1. Check the LED on the connector. No LED means no control signal from the PLC.
2. Measure the coil resistance (24 V DC coil: 20 to 24 Ω). Replace coil CVB-C24 if open.
3. Use the manual override. If the spool does not move, flush the station.

## p. 23 · CVB-V02 · Slow actuation or actuator drift
**Symptoms:** actuators move slowly, cylinders drift when the valve is centred, loss of position.
**Likely causes:** internal leakage across worn spools; pilot pressure too low.
**Checks:**
1. Check the pilot pressure (minimum 25 bar).
2. Block the actuator ports and check for drift to separate valve leakage from cylinder leakage.

## p. 24 · CVB-V03 · External leak at the valve block
**Symptoms:** oil leaking from the valve block, between stations, at the ports or under the solenoids.
**Likely causes:** damaged O-rings between stations; loose tie rods; porous port fittings.
**Checks:**
1. Retighten the tie rods to 25 Nm in a cross pattern.
2. Replace the station O-rings with kit CVB-OR-12.
