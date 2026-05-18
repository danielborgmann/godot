#include "register_types.h"

#include "audio_analyzer.h"

void initialize_audio_analyzer_module(ModuleInitializationLevel p_level) {
	if (p_level == MODULE_INITIALIZATION_LEVEL_SCENE) {
		GDREGISTER_CLASS(AudioAnalyzer);
	}
}

void uninitialize_audio_analyzer_module(ModuleInitializationLevel p_level) {
}
