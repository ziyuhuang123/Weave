#include <Python.h>

PyMODINIT_FUNC PyInit__hip_routing_native(void) {
    static PyModuleDef module = {
        PyModuleDef_HEAD_INIT,
        "_hip_routing_native",
        nullptr,
        -1,
        nullptr,
    };
    return PyModule_Create(&module);
}
