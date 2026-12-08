CROSS ?= riscv64-linux-gnu-
HOSTCC ?= cc

CFLAGS = -O2 -Wall -Wextra -pthread -I../include

all: dio_smoke_on dio_smoke_off native

dio_smoke_on: dio_smoke.c ../include/diollama.h
	$(CROSS)gcc $(CFLAGS) -static -DDIO_INSTRUMENTATION=1 -o $@ $<

dio_smoke_off: dio_smoke.c ../include/diollama.h
	$(CROSS)gcc $(CFLAGS) -static -DDIO_INSTRUMENTATION=0 -o $@ $<

# Host build with instrumentation requested: every call must be a no-op.
native: dio_smoke.c ../include/diollama.h
	$(HOSTCC) $(CFLAGS) -DDIO_INSTRUMENTATION=1 -o dio_smoke_native $<
	./dio_smoke_native

clean:
	rm -f dio_smoke_on dio_smoke_off dio_smoke_native

.PHONY: all native clean
